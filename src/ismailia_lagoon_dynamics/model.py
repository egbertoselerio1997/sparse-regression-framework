"""Sparse log-concentration regression with hydraulic stage-contrast supervision.

Requires NumPy and SciPy. Arrays use one row per sampling date in ascending
order. Stage columns are aerated, facultative and maturation, in that order.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def _days(dates):
    dates = np.asarray(dates, dtype="datetime64[D]")
    if dates.ndim != 1 or not len(dates) or np.isnat(dates).any():
        raise ValueError("Supply a nonempty vector of valid dates.")
    if np.any(np.diff(dates).astype(int) <= 0):
        raise ValueError("Dates must be unique and increasing.")
    return dates


def inlet_features(dates, flow, temperature, inlet, *, hinges=False, calendar=False,
                   arrival=False, flow_departure=False):
    """Return eligible source-row indices and the ten (optionally twelve) columns.

    inlet has BOD5 and TSS columns. Output order is three log-history windows
    per analyte, log relative flow, centered temperature, annual sine and
    cosine, then optional positive parts of temperature and log relative flow.
    With arrival=True return date × stage × predictor, replacing the oldest
    BOD window at each stage. flow_departure centers log flow on its 31-day history.
    """
    dates = _days(dates)
    flow, temperature, inlet = [np.asarray(x, dtype=float) for x in (flow, temperature, inlet)]
    n = len(dates)
    if flow.shape != (n,) or temperature.shape != (n,) or inlet.shape != (n, 2):
        raise ValueError("Inlet arrays must align with the dates.")
    if not all(np.isfinite(x).all() for x in (flow, temperature, inlet)):
        raise ValueError("Inlet measurements must be finite.")
    if np.any(flow <= 0) or np.any(inlet <= 0):
        raise ValueError("Flow and inlet concentrations must be positive.")
    eligible = np.flatnonzero((dates[30:] - dates[:-30]).astype(int) == 30) + 30
    if arrival and calendar:
        raise ValueError("Arrival windows require a hydraulic age axis.")
    features = []
    residence = np.cumsum([45450, 225360, 225150]) / 90000
    arrival_ages = np.maximum(0, residence[:, None, None] * np.array([1, 2])[None, :, None]
                              + np.array([-1, 0, 1]))
    for t in eligible:
        ages = np.arange(31) if calendar else np.r_[0, np.cumsum(flow[t-29:t+1][::-1]) / 90000]
        if ages[-1] < 20:
            raise ValueError("The inlet history covers fewer than 20 nominal-flow days.")
        row = []
        for series in inlet.T:
            values = np.interp(np.arange(21), ages, np.log(series[t-30:t+1][::-1]))
            row.extend([values[:3].mean(), values[3:8].mean(), values[8:].mean()])
        phase = 2 * np.pi * (dates[t] - dates[t].astype("datetime64[Y]")).astype(int) / 365.25
        log_flow, temp = np.log(flow[t] / 90000), temperature[t] - 20
        if flow_departure:
            log_flow -= np.mean(np.log(flow[t-30:t+1] / 90000))
        row.extend([log_flow, temp, np.sin(phase), np.cos(phase)])
        if hinges:
            row.extend([max(0, temp), max(0, log_flow)])
        if arrival:
            row = np.tile(row, (3, 1))
            row[:, 2] = np.interp(arrival_ages, ages, np.log(inlet[t-30:t+1, 0][::-1])).mean(axis=(1, 2))
        features.append(row)
    shape = (len(eligible), 3) if arrival else (len(eligible),)
    return eligible, np.asarray(features).reshape(*shape, 12 if hinges else 10)


def _contrast_operators(dates, flow, active_counts, *, same_day=False, edge_volumes=(225360, 225150)):
    """Sparse differences on common support across all assumed configurations."""
    operators = [[] for _ in active_counts]
    boundaries = np.r_[0, np.flatnonzero(np.diff(dates).astype(int) != 1) + 1, len(dates)]
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        volume = np.cumsum(flow[start:end])
        for k, current in enumerate(volume):
            for stage, cell_volume in enumerate(edge_volumes, start=1):
                if current - 2 * cell_volume < volume[0]:
                    continue
                targets = current - active_counts * cell_volume
                if same_day:
                    targets.fill(current)
                for rows, target in zip(operators, targets):
                    hi = int(np.searchsorted(volume, target))
                    lo = max(0, hi - 1)
                    frac = (target - volume[lo]) / (volume[hi] - volume[lo]) if hi != lo else 1.0
                    rows.append(((3*(start+k)+stage, 1.0),
                                 (3*(start+lo)+stage-1, frac-1),
                                 (3*(start+hi)+stage-1, -frac)))
    matrices = []
    for rows in operators:
        cols = [col for row in rows for col, _ in row]
        data = [value for row in rows for _, value in row]
        matrices.append(sparse.csr_matrix((data, (np.repeat(np.arange(len(rows)), 3), cols)),
                                          shape=(len(rows), 3*len(dates))))
    return matrices


def transfer_features(dates, flow, temperature, inlet, *, common_window=False):
    """Return eligible indices and date × stage × indicator × seven predictors.

    The first term is the log routed inlet. Two departures compare recent and
    older inlet concentrations against it. The last four terms are flow
    departure, centered temperature and annual sine and cosine. The
    common-window control uses the 3–7 window as the anchor at every outlet.
    """
    rows, base = inlet_features(dates, flow, temperature, inlet, flow_departure=True)
    by_indicator = []
    for i in (0, 1):
        if common_window:
            anchor = np.repeat(base[:, 3*i+1, None], 3, axis=1)
        else:
            ordered = np.asarray(inlet)[:, [i, 1-i]]
            _, routed = inlet_features(dates, flow, temperature, ordered, arrival=True, flow_departure=True)
            anchor = routed[:, :, 2]
        recent = base[:, 3*i, None] - anchor
        older = base[:, 3*i+2, None] - anchor
        operating = np.broadcast_to(base[:, None, 6:10], (len(rows), 3, 4))
        by_indicator.append(np.concatenate((np.stack((anchor, recent, older), axis=-1), operating), axis=-1))
    return rows, np.stack(by_indicator, axis=2)


def fit_transfer(dates, flow, features, outlets, *, anchored=True, contrast_weight=0.1, penalty=0.02,
                 edge_volumes=(225360, 225150)):
    """Fit one analyte on its stage-specific features. predict() returns mg/L."""
    x = np.asarray(features)
    y = np.asarray(outlets)
    if x.shape != (len(dates), 3, 7) or y.shape != (len(dates), 3):
        raise ValueError("Supply seven features and one outlet concentration per date and stage.")
    if anchored:
        y = y / np.exp(x[:, :, 0])
    reg = fit(dates, flow, x, y, penalty=penalty, contrast_weight=contrast_weight, edge_volumes=edge_volumes)
    if anchored:
        reg.slopes[:, 0] += 1.
    return reg


@dataclass
class StageRegression:
    intercept: np.ndarray
    slopes: np.ndarray

    def predict(self, features):
        """Predict three outlet concentrations from inlet features alone."""
        x = np.asarray(features)
        if x.ndim == 3:
            return np.exp(np.einsum("nsk,sk->ns", x, self.slopes) + self.intercept)
        return np.exp(x @ self.slopes.T + self.intercept)


def fit(dates, flow, features, outlets, *, contrast_weight, penalty,
        active_counts=(1, 2), contrast_mode="worst", edge_volumes=(225360, 225150)):
    """Fit one indicator at three outlets. Pass only eligible training rows.

    Supply the original flow and the corresponding rows returned by
    inlet_features. Set contrast_weight to zero for independent regressions.
    """
    dates = _days(dates)
    flow, x, y = [np.asarray(a, dtype=float) for a in (flow, features, outlets)]
    n = len(dates)
    if (flow.shape != (n,) or x.ndim not in (2, 3) or len(x) != n or y.shape != (n, 3)
            or (x.ndim == 3 and x.shape[1] != 3)):
        raise ValueError("Expected aligned flow, feature matrix and three outlet columns.")
    if not all(np.isfinite(a).all() for a in (flow, x, y)) or np.any(flow <= 0) or np.any(y <= 0):
        raise ValueError("Expected finite observations and positive flow and concentrations.")
    counts = np.asarray(active_counts, dtype=float)
    if counts.ndim != 1 or not len(counts) or not np.isin(counts, [1, 2]).all():
        raise ValueError("Use one or two active downstream cells per scenario.")
    if contrast_mode not in {"worst", "midpoint", "same_day", "disagreement"}:
        raise ValueError("Unknown contrast mode.")
    if not np.isfinite([contrast_weight, penalty]).all() or min(contrast_weight, penalty) < 0:
        raise ValueError("Loss weights must be finite and nonnegative.")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[np.ptp(x, axis=0) == 0] = 1
    if x.ndim == 2:
        design = sparse.kron(np.column_stack((np.ones(n), (x-mean)/scale)), sparse.eye(3), format="csr")
    else:
        terms = np.concatenate((np.ones((n, 3, 1)), (x-mean)/scale), axis=2)
        width = terms.shape[2]
        rows = np.repeat(np.arange(3*n), width)
        cols = np.tile((np.arange(3)[:, None] + 3*np.arange(width)).ravel(), n)
        design = sparse.csr_matrix((terms.ravel(), (rows, cols)), shape=(3*n, 3*width))
    response = np.log(y).ravel()
    if contrast_mode in {"worst", "same_day"}:
        counts = np.unique(counts)
    edge_volumes = np.asarray(edge_volumes, dtype=float)
    if edge_volumes.shape != (2,) or not np.isfinite(edge_volumes).all() or np.any(edge_volumes <= 0):
        raise ValueError("Supply positive volumes for the two observed edges.")
    routes = (_contrast_operators(dates, flow, counts, same_day=contrast_mode == "same_day",
                                  edge_volumes=edge_volumes) if contrast_weight else [])
    if routes and contrast_mode == "midpoint":
        routes = [sum(routes) / len(routes)]
    if routes and contrast_mode == "disagreement":
        if len(routes) != 2 or len(np.unique(counts)) != 2:
            raise ValueError("The disagreement control needs two distinct routing scenarios.")
        routes = [(routes[0] - routes[1]) / 2]
    m = routes[0].shape[0] if routes else 0
    if contrast_weight and not m:
        raise ValueError("No training edges have upstream support in every scenario.")
    # max(|a|, |b|) = |(a+b)/2| + |(a-b)/2|. This gives a weighted
    # LAD problem whose dual has only three intercept equalities and two
    # inequalities per slope, regardless of the number of training dates.
    if len(routes) == 2:
        a, b = routes
        routes = [(a + b) / 2, (a - b) / 2]
    blocks = [design] + [route @ design for route in routes]
    stacked = sparse.vstack(blocks, format="csc")
    targets = np.concatenate([response] + [route @ response for route in routes])
    weights = np.r_[np.full(3*n, 1/(3*n)), np.full(m*len(routes), contrast_weight/max(m, 1))]
    slope_rows = stacked[:, 3:].T
    k = slope_rows.shape[0]
    result = linprog(-targets, A_ub=sparse.vstack((slope_rows, -slope_rows)),
                     b_ub=np.full(2*k, penalty/3), A_eq=stacked[:, :3].T, b_eq=np.zeros(3),
                     bounds=np.column_stack((-weights, weights)), method="highs-ds")
    if not result.success:
        raise RuntimeError(result.message)
    upper, lower = np.split(result.ineqlin.marginals, 2)
    coef = np.r_[-result.eqlin.marginals, lower - upper].reshape(-1, 3)
    slopes = coef[1:].T / scale
    offset = slopes @ mean if x.ndim == 2 else (slopes*mean).sum(axis=1)
    return StageRegression(coef[0] - offset, slopes)
