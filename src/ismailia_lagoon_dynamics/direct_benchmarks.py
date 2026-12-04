"""Tune comparators using the same hydraulic and returned-assay predictors."""

import json
from itertools import product
from time import perf_counter
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import ElasticNet
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from .article_evaluation import scales_for
from .development import write_rows
from .inlet_departure import arrival_departure
from .mode_study import site_data
from .pooling_study import OUT
from .returned_state import state_reference, state_design

GRIDS = {
    "direct_elastic": [dict(alpha=a, mix=m) for a, m in product((0.002, 0.02, 0.08), (0.2, 0.8))],
    "direct_cat": [
        dict(depth=d, rounds=r, rate=eta)
        for d, r, eta in ((2, 150, 0.025), (3, 200, 0.05), (5, 300, 0.05))
    ],
    "direct_forest": [dict(leaf=k, trees=150) for k in (5, 20, 50)],
}


def estimator(name, p):
    if name == "direct_elastic":
        return ElasticNet(alpha=p["alpha"], l1_ratio=p["mix"], max_iter=15000, tol=1e-6)
    if name == "direct_cat":
        return CatBoostRegressor(
            iterations=p["rounds"],
            depth=p["depth"],
            learning_rate=p["rate"],
            loss_function="MAE",
            random_seed=42,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        )
    return ExtraTreesRegressor(
        n_estimators=p["trees"], min_samples_leaf=p["leaf"], n_jobs=4, random_state=42
    )


def fit_predict(name, options, tr, va, y, *, only_discharge=False):
    fitting = 0.0
    result = np.empty_like(va.offset)
    for stage in [y.shape[1] - 1] if only_discharge else range(y.shape[1]):
        for j in range(2):
            model = estimator(name, options)
            response = (np.log(y[:, stage, j]) - tr.center[stage, j]) / tr.scale[stage, j]
            if options["anchor"]:
                response -= tr.offset[:, stage, j]
            tick = perf_counter()
            model.fit(tr.x[:, stage, j], response)
            fitting += perf_counter() - tick
            estimated = model.predict(va.x[:, stage, j])
            if options["anchor"]:
                estimated += va.offset[:, stage, j]
            result[:, stage, j] = np.exp(va.center[stage, j] + va.scale[stage, j] * estimated)
    return result, fitting


def develop():
    selections = {}
    for site in ("external", "holdout"):
        d, _, x, y, cuts, _ = site_data(site)
        x = arrival_departure(site, d, x)
        choices = {}
        trials = []
        for name, grid in GRIDS.items():
            for n, end in zip(cuts, cuts[1:]):
                mask = d[n:end] >= d[n - 1] + np.timedelta64(6, "D")
                ref = state_reference(x[:n], y[:n])
                scales = scales_for(y[:n])
                for horizon in (2.0, 7.0, 45.0):
                    tr = state_design(d[:n], x[:n], y[:n], ref, horizon=horizon, upstream=False)
                    va = state_design(d[n:end], x[n:end], y[n:end], ref, horizon=horizon, upstream=False)
                    for p, anchor in product(grid, (True, False)):
                        opts = dict(**p, horizon=horizon, anchor=anchor)
                        pred, _ = fit_predict(name, opts, tr, va, y[:n], only_discharge=True)
                        errors = abs(pred[mask, -1] - y[n:end][mask, -1]).mean(0)
                        trials.append(
                            dict(
                                model=name,
                                settings=json.dumps(opts),
                                fold=int(n),
                                score=float(np.mean(errors / scales)),
                            )
                        )
            groups = {}
            for r in trials:
                if r["model"] == name:
                    groups.setdefault(r["settings"], []).append(r["score"])
            best = min(groups, key=lambda k: np.mean(groups[k]))
            choices[name] = dict(settings=json.loads(best), validation=float(np.mean(groups[best])))
            write_rows(OUT / f"{site}_direct_trials.csv", trials)
            print(site, name, choices[name], flush=True)
        selections[site] = choices
    (OUT / "direct_selection.json").write_text(json.dumps(selections, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        develop()
