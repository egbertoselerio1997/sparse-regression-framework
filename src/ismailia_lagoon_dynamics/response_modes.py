"""Sparse hydraulic regression in locally estimated response coordinates."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Lasso


def hydraulic_design(routed):
    """Pair routed levels and recent-to-old inlet changes with operating covariates."""
    x = np.asarray(routed, dtype=float)
    if x.ndim != 4 or x.shape[-1] < 7 or not np.isfinite(x).all():
        raise ValueError("Expected finite date by stage by analyte hydraulic features.")
    return np.concatenate((x[..., 0], x[..., 1] - x[..., 2], x[:, :, 0, 3:7]), axis=-1)


@dataclass
class HydraulicResponseModes:
    center: np.ndarray
    scale: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    intercept: np.ndarray
    slopes: np.ndarray
    floor: np.ndarray
    log_scale: bool
    mode_slopes: np.ndarray
    rotations: np.ndarray

    def predict(self, design):
        x = (np.clip(design, self.lower, self.upper) - self.center) / self.scale
        fitted = self.intercept + np.einsum("nsk,skj->nsj", x, self.slopes)
        return np.exp(fitted) if self.log_scale else np.maximum(self.floor, fitted)


def fit_modes(design, concentration, *, alpha, coordinate, response, bounded):
    """Estimate stage equations using aligned pairs from the calibration partition."""
    x, y = np.asarray(design), np.asarray(concentration)
    if (
        x.ndim != 3
        or y.ndim != 3
        or x.shape[:2] != y.shape[:2]
        or not len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.any(y <= 0)
    ):
        raise ValueError("Supply aligned finite features and positive concentrations.")
    if response not in ("log", "level") or coordinate not in ("axes", "modes", "leading") or alpha <= 0:
        raise ValueError("Unsupported response coordinates or penalty.")
    lower, upper = np.quantile(x, [0.05, 0.95] if bounded else [0.0, 1.0], axis=0)
    clipped = np.clip(x, lower, upper)
    center, scale = clipped.mean(0), clipped.std(0)
    scale[np.ptp(clipped, axis=0) < 1e-10] = 1.0
    x = (clipped - center) / scale
    target = np.log(y) if response == "log" else y
    intercept = target.mean(0)
    spread = target.std(0)
    spread[spread < 1e-10] = 1.0
    z = (target - intercept) / spread
    rotations, mode_slopes, slopes = [], [], []
    for stage in range(y.shape[1]):
        rotation = np.eye(y.shape[2])
        if coordinate != "axes":
            _, vectors = np.linalg.eigh(z[:, stage].T @ z[:, stage] / len(y))
            rotation = vectors[:, ::-1]
        modes = z[:, stage] @ rotation
        b = np.zeros((x.shape[-1], modes.shape[-1]))
        for j in range(1 if coordinate == "leading" else modes.shape[-1]):
            reg = Lasso(alpha=alpha, fit_intercept=False, max_iter=20000, tol=1e-7)
            b[:, j] = reg.fit(x[:, stage], modes[:, j]).coef_
        rotations.append(rotation)
        mode_slopes.append(b)
        slopes.append((b @ rotation.T) * spread[stage])
    return HydraulicResponseModes(
        center,
        scale,
        lower,
        upper,
        intercept,
        np.array(slopes),
        0.5 * y.min(0),
        response == "log",
        np.array(mode_slopes),
        np.array(rotations),
    )
