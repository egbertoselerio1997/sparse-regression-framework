"""Validate and assess hydraulic regression with delayed assays on matched information."""

import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from . import benchmark_device as bench, external_case as urban
from .article_evaluation import extra_predict, scales_for, score
from .assay_update import HydraulicAssayRegression, available_assays, condition, increment_covariance
from .development import predict, write_rows
from .development_diagnostics import block_scores
from .mode_study import site_data, TREES, EXTRA
from .model import _contrast_operators
from .response_modes import fit_modes
from .tuned_comparison import RAW, records

OUT = Path("results/assay")
TUNED = Path("results/tuned")
KEY = "hydraulic_assay"
SETTINGS = [(0.0, 0.0, 1, 0.1)] + list(product((3.0, 14.0, 60.0), (0.0, 0.5, 1.0), (1, 3), (0.1, 1.0)))


def mean_fit(x, y, alpha):
    return fit_modes(x, y, alpha=alpha, coordinate="axes", response="log", bounded=True)


def validation_predictions(prefix, d, q, x, y, indices):
    names = TREES + EXTRA if prefix == "holdout" else TREES
    opts = {
        r["model"]: json.loads(r["settings"])
        for r in records(TUNED / f"{prefix}_comparator_selected.csv")
    }
    if prefix == "holdout":
        inputs = {expanded: bench.workload(RAW, "joint", expanded)[2] for expanded in (False, True)}
        with np.load("results/development_results/predictions.npz") as archived:
            np.testing.assert_array_equal(archived["dates"], d[indices[0] : indices[-1]])
            tabicl = archived["tabicl"]
        assert (
            next(r["members"] for r in records(TUNED / "holdout_selected.csv") if r["model"] == "tabicl")
            == "8"
        )
    else:
        inputs = {False: urban.load(Path("data/external/water-treatment.data"))[5]}
    folds = []
    for start, stop in zip(indices, indices[1:]):
        forecasts = {}
        for name in names:
            if name == "tabicl":
                forecasts[name] = tabicl[start - indices[0] : stop - indices[0]]
                continue
            options = opts[name]
            features = inputs[options.get("expanded", False)]
            if name in ("lightgbm", "extra_trees", "elastic_net"):
                forecasts[name] = extra_predict(
                    name, options, features[:start], y[:start], features[start:stop]
                )
            else:
                forecasts[name] = predict(
                    name, options, d[:stop], q[:stop], features[:stop], y[:start], None
                )[0]
        folds.append((start, stop, forecasts))
    return folds


def develop():
    selected = {}
    for prefix in ("holdout", "external"):
        d, q, x, y, indices, _ = site_data(prefix)
        folds = validation_predictions(prefix, d, q, x, y, indices)
        candidates = [0.02, 0.08, 0.2]
        errors = {a: [] for a in candidates}
        for start, stop, _ in folds:
            for alpha in candidates:
                pred = mean_fit(x[:start], y[:start], alpha).predict(x[start:stop])
                errors[alpha].append(score(pred, y[start:stop], scales_for(y[:start])))
        alpha = min(candidates, key=lambda a: np.mean(errors[a]))
        trials = []
        for start, stop, forecasts in folds:
            forecasts[KEY] = mean_fit(x[:start], y[:start], alpha).predict(x[start:stop])
            cov = increment_covariance(d[:start], y[:start])
            obs = y[start:stop]
            lookup = available_assays(d[start:stop])
            eligible = d[start:stop] >= d[start - 1] + np.timedelta64(6, "D")
            for model, base in forecasts.items():
                for tau, c, m, h in SETTINGS:
                    pred = condition(base, obs, cov, lookup, tau, c, m, h)
                    trials.append(
                        dict(
                            model=model,
                            tau=tau,
                            coupling=c,
                            memory=m,
                            noise=h,
                            n_train=start,
                            n_val=int(eligible.sum()),
                            score=score(pred[eligible], obs[eligible], scales_for(y[:start])),
                        )
                    )
        write_rows(OUT / f"{prefix}_trials.csv", trials)
        choices = {}
        for model in forecasts:
            group = {
                setting: np.mean(
                    [
                        r["score"]
                        for r in trials
                        if r["model"] == model
                        and tuple(r[k] for k in ("tau", "coupling", "memory", "noise")) == setting
                    ]
                )
                for setting in SETTINGS
            }
            for key, allowed in [(model, SETTINGS)] + (
                [("own_assay", [a for a in SETTINGS if a[1] == 0])] if model == KEY else []
            ):
                best = min(allowed, key=group.get)
                choices[key] = dict(
                    tau=best[0], coupling=best[1], memory=best[2], noise=best[3], validation=group[best]
                )
        # Independently calibrate the availability sensitivity with only flow, season and temperature.
        operational = x[:, :, 4:]
        operational_scores = {}
        for a in candidates:
            scores = []
            for start, stop, _ in folds:
                base = mean_fit(operational[:start], y[:start], a).predict(operational[start:stop])
                scores.append(score(base, y[start:stop], scales_for(y[:start])))
            operational_scores[a] = np.mean(scores)
        op_alpha = min(operational_scores, key=operational_scores.get)
        op_trials = {setting: [] for setting in SETTINGS}
        for start, stop, _ in folds:
            base = mean_fit(operational[:start], y[:start], op_alpha).predict(operational[start:stop])
            lookup = available_assays(d[start:stop])
            cov = increment_covariance(d[:start], y[:start])
            for setting in SETTINGS:
                pred = condition(base, y[start:stop], cov, lookup, *setting)
                eligible = d[start:stop] >= d[start - 1] + np.timedelta64(6, "D")
                op_trials[setting].append(
                    score(pred[eligible], y[start:stop][eligible], scales_for(y[:start]))
                )
        op_best = min(op_trials, key=lambda setting: np.mean(op_trials[setting]))
        selected[prefix] = dict(
            alpha=alpha, models=choices, operating=dict(alpha=op_alpha, update=op_best)
        )
        write_rows(
            OUT / f"{prefix}_mean_trials.csv",
            [dict(alpha=a, fold=i + 1, score=v) for a in candidates for i, v in enumerate(errors[a])],
        )
    (OUT / "selection.json").write_text(json.dumps(selected, indent=2))


def paired(prefix, dates, obs, scales, forecasts, *, out=OUT):
    if prefix == "external":
        urban.paired_intervals(out, dates, obs, scales, forecasts, reference=KEY)
        return
    names = [k for k in forecasts if k != KEY]
    loss = {k: (abs(v[:, -1] - obs[:, -1]) / scales).mean(1) for k, v in forecasts.items()}
    delta = np.column_stack([loss[KEY] - loss[k] for k in names])
    years = dates.astype("datetime64[Y]")
    unique, counts = np.unique(years, return_counts=True)
    weights = counts[np.searchsorted(unique, years)] * len(unique) / len(years)
    rows = []
    for block in (14, 30, 60):
        boot = block_scores(delta * weights[:, None], dates, block=block)
        est = delta.mean(0)
        centered = boot - boot.mean(0)
        lo, hi = np.quantile(est + centered, [0.025, 0.975], axis=0)
        upper = est + np.quantile((-centered).max(axis=1), 0.95)
        rows.extend(
            dict(
                comparator=k,
                block=block,
                difference=est[i],
                lower=lo[i],
                upper=hi[i],
                simultaneous_upper=upper[i],
            )
            for i, k in enumerate(names)
        )
    write_rows(out / "holdout_paired.csv", rows)


def assess():
    selected = json.loads((OUT / "selection.json").read_text())
    for prefix, spec in selected.items():
        d, q, x, y, indices, volumes = site_data(prefix)
        n = len(y)
        names = TREES + EXTRA if prefix == "holdout" else TREES
        with np.load(TUNED / f"{prefix}_predictions.npz") as a:
            np.testing.assert_array_equal(d[n:], a["dates"])
            bases = {k: a[k] for k in names}
            obs = a["observed"] if prefix == "external" else None
        if obs is None:
            with np.load(TUNED / "holdout_observed.npz") as a:
                np.testing.assert_array_equal(a["dates"], d[n:])
                obs = a["observed"]
        settings = spec["models"][KEY]
        update_args = {k: settings[k] for k in ("tau", "coupling", "memory", "noise")}
        start = perf_counter()
        model = HydraulicAssayRegression.fit(d[:n], x[:n], y, alpha=spec["alpha"], **update_args)
        fit_elapsed = perf_counter() - start
        mean = model.baseline
        cov = model.covariance
        tick = perf_counter()
        bases[KEY] = mean.predict(x[n:])
        mean_total = fit_elapsed + perf_counter() - tick
        # Time a covariance estimate separately to add the same calibration work to each archived comparator.
        cov_start = perf_counter()
        increment_covariance(d[:n], y)
        cov_time = perf_counter() - cov_start
        np.savez_compressed(OUT / f"{prefix}_fit.npz", covariance=cov, **vars(mean))
        feature_names = (
            "arrival_bod",
            "arrival_solids",
            "recent_minus_older_bod",
            "recent_minus_older_solids",
            "flow_departure",
            "temperature",
            "annual_sine",
            "annual_cosine",
        )
        terms = []
        for stage in range(mean.intercept.shape[0]):
            for j, analyte in enumerate(("BOD", "solids")):
                terms.append(
                    dict(
                        location=stage + 1,
                        analyte=analyte,
                        term="intercept",
                        log_coefficient=mean.intercept[stage, j],
                        center="",
                        scale="",
                        lower="",
                        upper="",
                    )
                )
                for k, term in enumerate(feature_names):
                    terms.append(
                        dict(
                            location=stage + 1,
                            analyte=analyte,
                            term=term,
                            log_coefficient=mean.slopes[stage, k, j],
                            center=mean.center[stage, k],
                            scale=mean.scale[stage, k],
                            lower=mean.lower[stage, k],
                            upper=mean.upper[stage, k],
                        )
                    )
        write_rows(OUT / f"{prefix}_coefficients.csv", terms)
        lookup = available_assays(d[n:])
        baseline_rows = []
        for name, estimate in bases.items():
            mae = abs(estimate[:, -1] - obs[:, -1]).mean(axis=0)
            baseline_rows.append(
                dict(
                    model=name, score=score(estimate, obs, scales_for(y)), bod_mae=mae[0], tss_mae=mae[1]
                )
            )
        write_rows(OUT / f"{prefix}_baseline_scores.csv", baseline_rows)
        forecasts = {"inlet_only": bases[KEY]}
        timing_file = "training_times.csv" if prefix == "holdout" else "external_training_times.csv"
        times = {r["model"]: r for r in records(TUNED / timing_file) if r["model"] in names}
        times[KEY] = dict(model=KEY, fit_seconds=fit_elapsed, end_to_end_seconds=mean_total)
        for k, setting in spec["models"].items():
            source = KEY if k == "own_assay" else k
            tick = perf_counter()
            forecasts[k] = condition(
                bases[source],
                obs,
                cov,
                lookup,
                setting["tau"],
                setting["coupling"],
                setting["memory"],
                setting["noise"],
            )
            elapsed = perf_counter() - tick
            if k in times:
                row = times[k]
                row["fit_seconds"] = float(row["fit_seconds"]) + (0 if k == KEY else cov_time)
                row["end_to_end_seconds"] = (
                    float(row["end_to_end_seconds"]) + (0 if k == KEY else cov_time) + elapsed
                )
        operational = mean_fit(x[:n, :, 4:], y, spec["operating"]["alpha"]).predict(x[n:, :, 4:])
        forecasts["no_inlet_chemistry"] = condition(
            operational, obs, cov, lookup, *spec["operating"]["update"]
        )
        settings = spec["models"][KEY]
        forecasts["no_cross"] = condition(
            bases[KEY], obs, cov, lookup, settings["tau"], 0.0, settings["memory"], settings["noise"]
        )
        for shift in (0, 7):
            lag_lookup = available_assays(d[n:], (6 + shift, 3 + shift))
            forecasts[f"delay_{6 + shift}_{3 + shift}"] = condition(
                bases[KEY],
                obs,
                cov,
                lag_lookup,
                settings["tau"],
                settings["coupling"],
                settings["memory"],
                settings["noise"],
            )
        persistence = np.broadcast_to(np.median(y, axis=0), obs.shape).copy()
        indices, _ = lookup
        for j in range(2):
            keep = indices[:, j] >= 0
            persistence[keep, :, j] = obs[indices[keep, j], :, j]
        forecasts["persistence"] = persistence
        routes = _contrast_operators(d[n:], q[n:], np.array([1, 2]), edge_volumes=volumes)
        rows = []
        for k, pred in forecasts.items():
            mae = abs(pred[:, -1] - obs[:, -1]).mean(0)
            err = (np.log(pred) - np.log(obs)).reshape(-1, 2)
            contrast = np.maximum.reduce([abs(route @ err) for route in routes]).mean()
            rows.append(
                dict(
                    model=k,
                    score=score(pred, obs, scales_for(y)),
                    bod_mae=mae[0],
                    tss_mae=mae[1],
                    contrast=contrast,
                    edge_error=contrast,
                )
            )
        write_rows(OUT / f"{prefix}_scores.csv", sorted(rows, key=lambda r: r["score"]))
        write_rows(OUT / timing_file, list(times.values()))
        paired(prefix, d[n:], obs, scales_for(y), forecasts)
        np.savez_compressed(OUT / f"{prefix}_predictions.npz", dates=d[n:], observed=obs, **forecasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["develop", "assess"])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    proc = psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:4])
    develop() if args.phase == "develop" else assess()
