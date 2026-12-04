"""Sparse hydraulic concentration estimates conditioned on dated local assays."""

from dataclasses import dataclass

import numpy as np

from .model import _days
from .response_modes import HydraulicResponseModes, fit_modes


def increment_covariance(dates, concentration):
    """Estimate each location's covariance shape from paired daily log changes."""
    dates = _days(dates)
    y = np.asarray(concentration, dtype=float)
    if y.ndim != 3 or len(y) != len(dates) or not np.isfinite(y).all() or np.any(y <= 0):
        raise ValueError("Calibration requires aligned, finite and positive stage concentrations.")
    log_y = np.log(y)
    daily = np.diff(dates).astype(int) == 1
    delta = np.diff(log_y, axis=0)[daily]
    if len(delta) < 2:
        return np.stack([np.diag(np.maximum(v.var(axis=0), 1e-8)) for v in log_y.transpose(1, 0, 2)])
    delta -= delta.mean(axis=0)
    shape = np.einsum("nsj,nsk->sjk", delta, delta) / (len(delta) - 1)
    return shape + 1e-8 * np.eye(y.shape[-1])


def available_assays(dates, delays=(6, 1)):
    """Last sample index eligible on each prediction date, separately by analyte."""
    days = _days(dates).astype(int)
    delay = np.asarray(delays)
    if (
        delay.ndim != 1
        or not delay.size
        or not np.issubdtype(delay.dtype, np.integer)
        or (delay < 1).any()
    ):
        raise ValueError("Supply a positive integer reporting delay for each analyte.")
    return np.searchsorted(days, days[:, None] - delay, side="right") - 1, days


def _history_indices(last, observed, memory):
    # Missing results do not consume a memory slot. Each column contains one analyte.
    lag = np.arange(memory)
    columns = []
    for j, latest in enumerate(last.T):
        reported = np.flatnonzero(np.isfinite(observed[:, j]))
        rank = np.searchsorted(reported, latest, side="right")[:, None] - 1 - lag
        index = np.full(rank.shape, -1)
        valid = rank >= 0
        index[valid] = reported[rank[valid]]
        columns.append(index)
    return np.column_stack(columns)


def condition(baseline, observations, covariance, lookup, tau, coupling, memory=1, noise=0.1):
    """Update each baseline using only eligible observations. NaN denotes a missing assay."""
    base = np.asarray(baseline, dtype=float)
    obs = np.asarray(observations, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    last, days = lookup
    if base.ndim != 3 or base.shape != obs.shape or not np.isfinite(base).all() or np.any(base <= 0):
        raise ValueError("Supply aligned positive baselines and an assay array of the same shape.")
    n, stages, analytes = base.shape
    if cov.shape != (stages, analytes, analytes) or last.shape != (n, analytes) or len(days) != n:
        raise ValueError("Dates, covariance matrices and reporting delays must align with the baselines.")
    if np.isinf(obs).any() or np.any(obs <= 0):
        raise ValueError("Assays must be positive or missing (NaN).")
    if (
        not isinstance(memory, (int, np.integer))
        or memory < 1
        or not np.isfinite([tau, noise, coupling]).all()
        or tau < 0
        or noise <= 0
        or not 0 <= coupling <= 1
    ):
        raise ValueError("Invalid covariance or assay history setting.")
    if tau == 0:
        return base.copy()

    targets = np.repeat(np.arange(analytes), memory)
    default_index = last[:, targets] - np.tile(np.arange(memory), analytes)
    updates = np.zeros_like(base)
    for stage, sample_cov in enumerate(cov):
        observed = obs[:, stage]
        index = default_index if np.isfinite(observed).all() else _history_indices(last, observed, memory)
        valid = index >= 0
        ages = days[:, None] - days[np.maximum(index, 0)]
        temporal = np.exp(-abs(ages[:, :, None] - ages[:, None, :]) / tau)
        temporal *= valid[:, :, None] & valid[:, None, :]
        decay = valid * np.exp(-ages / tau)

        sigma = coupling * sample_cov + (1 - coupling) * np.diag(sample_cov.diagonal())
        history_cov = temporal * sigma[targets[:, None], targets]
        history_cov += np.diag(noise * sigma.diagonal()[targets])
        residual = np.zeros_like(ages, dtype=float)
        t, slot = np.nonzero(valid)
        j = targets[slot]
        rows = index[t, slot]
        residual[t, slot] = np.log(observed[rows, j] / base[rows, stage, j])
        weights = np.linalg.solve(history_cov, residual[..., None])[..., 0]
        updates[:, stage] = (weights * decay) @ sigma[targets, :]
    return base * np.exp(updates)


@dataclass
class HydraulicAssayRegression:
    baseline: HydraulicResponseModes
    covariance: np.ndarray
    tau: float
    coupling: float
    memory: int
    noise: float

    @classmethod
    def fit(cls, dates, design, concentrations, *, alpha, tau, coupling, memory, noise):
        baseline = fit_modes(
            design, concentrations, alpha=alpha, coordinate="axes", response="log", bounded=True
        )
        covariance = increment_covariance(dates, concentrations)
        return cls(baseline, covariance, tau, coupling, memory, noise)

    def predict(self, dates, design, observations=None, *, delays=(6, 1)):
        """Predict on a dated sequence. Include its history and use NaN for unavailable samples."""
        base = self.baseline.predict(design)
        lookup = available_assays(dates, delays)
        if observations is None:
            observations = np.full_like(base, np.nan)
        return condition(
            base, observations, self.covariance, lookup, self.tau, self.coupling, self.memory, self.noise
        )
