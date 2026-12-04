"""Sparse hydraulic regression about an observed, time-decayed laboratory level."""

from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import Lasso

from .assay_update import available_assays


def laboratory_state(dates, concentration, center, scale, horizon, delays, power=0.0):
    """Expose levels and last-sample deviations using only results available by each cutoff."""
    y = np.asarray(concentration, dtype=float)
    if np.isinf(y).any() or np.any(y <= 0) or not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("Supply positive assays or NaN, and a positive time horizon.")
    last, days = available_assays(dates, delays)
    if y.shape != (len(days), *center.shape) or center.shape[-1] != len(delays):
        raise ValueError("Assays must align with the calibration locations, analytes and sample dates.")
    standardized = (transform(y, power) - center) / scale
    level = np.zeros_like(y)
    last_change = np.zeros_like(y)
    for stage in range(y.shape[1]):
        for j, delay in enumerate(delays):
            valid = np.flatnonzero(np.isfinite(standardized[:, stage, j]))
            if not valid.size:
                continue
            values = standardized[valid, stage, j]
            elapsed = np.diff(days[valid])
            retention = np.exp(-elapsed / horizon)
            weighted = np.empty_like(values)
            weight = 1.0
            weighted[0] = values[0]
            # Normalize the weights across available samples, preserving gaps in calendar time.
            for i, a in enumerate(retention, 1):
                weight = 1 + a * weight
                weighted[i] = weighted[i - 1] + (values[i] - weighted[i - 1]) / weight
            ranks = np.searchsorted(valid, last[:, j], side="right") - 1
            use = ranks >= 0
            r = ranks[use]
            excess_age = days[use] - days[valid[r]] - delay
            freshness = np.exp(-excess_age / horizon)
            level[use, stage, j] = freshness * weighted[r]
            last_change[use, stage, j] = freshness * (values[r] - weighted[r])
    return level, last_change


def transform(y, power):
    return np.log(y) if power == 0 else (np.asarray(y) ** power - 1) / power


@dataclass
class StateDesign:
    x: np.ndarray
    offset: np.ndarray
    center: np.ndarray
    scale: np.ndarray

    power: float
    floor: np.ndarray

    def predict(self, fit):
        coef, inter = fit
        shape = self.offset + inter + np.einsum("nsjk,sjk->nsj", self.x, coef)
        z = self.center + self.scale * shape
        if self.power == 0:
            return np.exp(z)
        return np.maximum(self.floor**self.power, 1 + self.power * z) ** (1 / self.power)

    def fit(self, y, alpha, robust=False):
        z = (transform(y, self.power) - self.center) / self.scale - self.offset
        coef = np.zeros(self.x.shape[1:])
        inter = np.zeros(z.shape[1:])
        for stage in range(z.shape[1]):
            for j in range(z.shape[2]):
                x, response = self.x[:, stage, j], z[:, stage, j]
                weights = np.ones(len(z))
                model = Lasso(alpha=alpha, max_iter=10000, tol=1e-6)
                for _ in range(4 if robust else 1):
                    model.fit(x, response, sample_weight=weights)
                    error = np.abs(response - model.predict(x))
                    weights = np.minimum(1.0, 0.5 / np.maximum(error, 1e-8))
                coef[stage, j], inter[stage, j] = model.coef_, model.intercept_
        return coef, inter

    def fit_pooled(self, y, alpha, pooling):
        if pooling == "local":
            return self.fit(y, alpha)
        if pooling not in ("shared", "partial"):
            raise ValueError("Expected shared, partial or local slopes.")
        z = (transform(y, self.power) - self.center) / self.scale - self.offset
        n, stages, targets, width = self.x.shape
        slopes = np.zeros((stages, targets, width))
        intercept = np.zeros((stages, targets))
        for j in range(targets):
            design = self.x[:, :, j]
            centered = design - design.mean(0)
            target = z[:, :, j] - z[:, :, j].mean(0)
            common = centered.reshape(-1, width)
            if pooling == "partial":
                # Balance the root mean square size of common and stage indicator columns.
                separate = (centered[:, :, None, :] * np.eye(stages)[None, :, :, None]).reshape(
                    n * stages, -1
                )
                common = np.column_stack([common, stages**0.5 * separate])
            coef = (
                Lasso(alpha=alpha, fit_intercept=False, max_iter=20000, tol=1e-6)
                .fit(common, target.ravel())
                .coef_
            )
            slopes[:, j] = coef[:width]
            if pooling == "partial":
                slopes[:, j] += stages**0.5 * coef[width:].reshape(stages, width)
            intercept[:, j] = z[:, :, j].mean(0) - np.einsum("sk,sk->s", design.mean(0), slopes[:, j])
        return slopes, intercept


def state_reference(x, y, power=0.0):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (
        x.ndim != 3
        or y.ndim != 3
        or x.shape[:2] != y.shape[:2]
        or y.shape[-1] != 2
        or not len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.any(y <= 0)
    ):
        raise ValueError("Calibration needs aligned, finite predictors and positive paired stage assays.")
    lo, hi = np.quantile(x, [0.05, 0.95], axis=0)
    bounded = np.clip(x, lo, hi)
    scale = bounded.std(0)
    scale[np.ptp(bounded, axis=0) < 1e-10] = 1.0
    z = transform(y, power)
    spread = z.std(0)
    spread[spread < 1e-10] = 1.0
    return lo, hi, bounded.mean(0), scale, np.median(z, axis=0), spread, power, 0.5 * y.min(0)


def past_predictors(dates, design, observations, horizon, delays):
    """Mean of the predictor vectors on the same dates used in the target's anchor."""
    last, days = available_assays(dates, delays)
    past = np.zeros_like(design)
    for s in range(design.shape[1]):
        for j, delay in enumerate(delays):
            ids = np.flatnonzero(np.isfinite(observations[:, s, j]))
            if not len(ids):
                continue
            weighted = design[ids, s, j].copy()
            weight = 1.0
            for i, retention in enumerate(np.exp(-np.diff(days[ids]) / horizon), 1):
                weight = 1 + retention * weight
                weighted[i] = weighted[i - 1] + (weighted[i] - weighted[i - 1]) / weight
            ranks = np.searchsorted(ids, last[:, j], side="right") - 1
            use = ranks >= 0
            r = ranks[use]
            fresh = np.exp(-(days[use] - days[ids[r]] - delay) / horizon)
            past[use, s, j] = fresh[:, None] * weighted[r]
    return past


def state_design(
    dates,
    x,
    y,
    ref,
    *,
    horizon,
    upstream,
    delays=(6, 1),
    information="full",
    hydraulic=True,
    difference=False,
    hinges=False,
):
    lo, hi, mean, spread, center, scale, power, floor = ref
    x = np.asarray(x, dtype=float)
    if information not in ("full", "own", "inlet"):
        raise ValueError("Choose full, own, or inlet assay information.")
    if x.shape != (len(dates), *lo.shape) or not np.isfinite(x).all():
        raise ValueError("Supply a finite predictor array aligned with the calibrated features.")
    u = (np.clip(x, lo, hi) - mean) / spread
    level, change = laboratory_state(dates, y, center, scale, horizon, delays, power)
    if information == "inlet":
        level.fill(0)
        change.fill(0)
    n, s, j = level.shape
    cols = x.shape[2] if hydraulic else 0
    design = np.zeros((n, s, j, cols + (8 if upstream else 4)))
    if hydraulic:
        design[:, :, :, :cols] = u[:, :, None, :]
    for stage in range(s):
        for target in range(j):
            for k, source in enumerate((stage, stage - 1) if upstream else (stage,)):
                if source < 0:
                    continue
                a = cols + 4 * k
                design[:, stage, target, a] = level[:, source, target]
                design[:, stage, target, a + 1] = change[:, source, target]
                if information == "full":
                    design[:, stage, target, a + 2] = level[:, source, 1 - target]
                    design[:, stage, target, a + 3] = change[:, source, 1 - target]
    if hinges:
        design = np.concatenate((design, np.maximum(0.0, design)), axis=-1)
    if difference and information != "inlet":
        design -= past_predictors(dates, design, y, horizon, delays)
    return StateDesign(design, level, center, scale, power, floor)


@dataclass
class HydraulicMonitoringRegression:
    reference: tuple
    coefficients: tuple
    horizon: float
    information: str

    @classmethod
    def fit(
        cls, dates, design, measurements, *, horizon, alpha, pooling, information="full", delays=(6, 1)
    ):
        reference = state_reference(design, measurements)
        inputs = state_design(
            dates,
            design,
            measurements,
            reference,
            horizon=horizon,
            upstream=False,
            information=information,
            delays=delays,
        )
        coefficients = inputs.fit_pooled(measurements, alpha, pooling)
        return cls(reference, coefficients, horizon, information)

    def predict(self, dates, design, measurements=None, *, delays=(6, 1), information=None):
        """Estimate the sequence from strictly eligible results. Use NaN for an unavailable assay."""
        if measurements is None:
            measurements = np.full((len(dates), *self.reference[4].shape), np.nan)
        inputs = state_design(
            dates,
            design,
            measurements,
            self.reference,
            horizon=self.horizon,
            upstream=False,
            delays=delays,
            information=information or self.information,
        )
        return inputs.predict(self.coefficients)
