"""Score the fixed monitoring models and matched-information comparators."""

import json
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

from .article_evaluation import scales_for, score
from .assay_study import OUT as ASSAY, KEY, paired
from .development import write_rows
from .direct_benchmarks import fit_predict
from .inlet_departure import arrival_departure
from .mode_study import site_data, TREES, EXTRA
from .model import _contrast_operators
from .pooling_study import OUT, earlier_fold_selection, development_ranking
from .returned_state import HydraulicMonitoringRegression, state_design, state_reference
from .tuned_comparison import records

TERMS = (
    "arrival_bod",
    "arrival_solids",
    "recent_old_bod",
    "recent_old_solids",
    "flow_departure",
    "temperature",
    "annual_sine",
    "annual_cosine",
    "current_arrival_bod",
    "current_arrival_solids",
    "own_level",
    "own_last_change",
    "other_level",
    "other_last_change",
)


def assess():
    earlier_fold_selection()
    development_ranking()
    config = json.loads((OUT / "selection.json").read_text())
    direct = json.loads((OUT / "direct_selection.json").read_text())
    for site, variants in config.items():
        d, q, compact, y, _, volumes = site_data(site)
        x = arrival_departure(site, d, compact)
        n = len(y)
        names = TREES + EXTRA if site == "holdout" else TREES
        with np.load(ASSAY / f"{site}_predictions.npz") as archive:
            np.testing.assert_array_equal(d[n:], archive["dates"])
            obs = archive["observed"]
            preds = {k: archive[k] for k in (*names, "persistence")}
        timefile = "training_times.csv" if site == "holdout" else "external_training_times.csv"
        times = [r for r in records(ASSAY / timefile) if r["model"] in names]
        for config_name, info, tag in (
            ("full", "full", KEY),
            ("own", "own", "own_assay"),
            ("inlet", "inlet", "inlet_only"),
            ("operating", "full", "no_inlet_chemistry"),
        ):
            features = compact[:, :, 4:8] if config_name == "operating" else x
            t0 = perf_counter()
            eq = HydraulicMonitoringRegression.fit(
                d[:n], features[:n], y, information=info, **variants[config_name]
            )
            t1 = perf_counter()
            preds[tag] = eq.predict(d[n:], features[n:], obs)
            elapsed = perf_counter() - t0
            if tag != KEY:
                continue
            times.append(dict(model=KEY, fit_seconds=t1 - t0, end_to_end_seconds=elapsed))
            preds["no_cross"] = eq.predict(d[n:], features[n:], obs, information="own")
            preds["no_assays_fixed"] = eq.predict(d[n:], features[n:], information="inlet")
            for delays in ((6, 3), (13, 10)):
                preds["delay_%d_%d" % delays] = eq.predict(d[n:], features[n:], obs, delays=delays)
            coef, inter = eq.coefficients
            lo, hi, mean, spread, center, scale, _, _ = eq.reference
            np.savez_compressed(
                OUT / f"{site}_fit.npz",
                coef=coef,
                intercept=inter,
                lower=lo,
                upper=hi,
                mean=mean,
                spread=spread,
                center=center,
                scale=scale,
            )
            rows = [
                dict(stage=s + 1, analyte=("BOD", "solids")[j], term=name, beta=coef[s, j, k])
                for s in range(3)
                for j in range(2)
                for k, name in enumerate(TERMS)
            ]
            write_rows(OUT / f"{site}_coefficients.csv", rows)
        for name, selection in direct[site].items():
            opt = selection["settings"]
            t0 = perf_counter()
            ref = state_reference(x[:n], y)
            tr = state_design(d[:n], x[:n], y, ref, horizon=opt["horizon"], upstream=False)
            constructed = perf_counter() - t0
            va = state_design(d[n:], x[n:], obs, ref, horizon=opt["horizon"], upstream=False)
            pred, fit_time = fit_predict(name, opt, tr, va, y)
            preds[name] = pred
            times.append(
                dict(
                    model=name, fit_seconds=constructed + fit_time, end_to_end_seconds=perf_counter() - t0
                )
            )
        scales = scales_for(y)
        routes = _contrast_operators(d[n:], q[n:], np.array([1, 2]), edge_volumes=volumes)
        scores = []
        for name, pred in preds.items():
            mae = abs(pred[:, -1] - obs[:, -1]).mean(0)
            residual = (np.log(pred) - np.log(obs)).reshape(-1, 2)
            contrast = np.maximum.reduce([abs(route @ residual) for route in routes]).mean()
            scores.append(
                dict(
                    model=name,
                    score=score(pred, obs, scales),
                    bod_mae=mae[0],
                    tss_mae=mae[1],
                    contrast=contrast,
                    edge_error=contrast,
                )
            )
        write_rows(OUT / f"{site}_scores.csv", sorted(scores, key=lambda r: r["score"]))
        write_rows(OUT / timefile, times)
        paired(site, d[n:], obs, scales, preds, out=OUT)
        np.savez_compressed(OUT / f"{site}_predictions.npz", dates=d[n:], observed=obs, **preds)
        inlet = [r for r in records(ASSAY / f"{site}_baseline_scores.csv") if r["model"] in names]
        row = next(r for r in scores if r["model"] == "inlet_only")
        inlet.append({k: (KEY if k == "model" else row[k]) for k in inlet[0]})
        write_rows(OUT / f"{site}_baseline_scores.csv", inlet)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        assess()
