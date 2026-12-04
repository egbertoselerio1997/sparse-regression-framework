"""Freeze model settings, generate predictions, then score the reserved period."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from time import perf_counter

from . import benchmark_device as bench
from .development import predict, write_rows
from .development_diagnostics import block_scores
from .model import _contrast_operators, fit_transfer, transfer_features
import numpy as np
import psutil


EXTRA = {
    "lightgbm": [dict(expanded=e, depth=d, rounds=r) for e,d,r in product((False,True),(3,6),(150,300))],
    "extra_trees": [dict(expanded=e, leaf=l) for e,l in product((False,True),(5,15,30))],
    "elastic_net": [dict(expanded=e, alpha=a) for e,a in product((False,True),(.001,.01,.1))],
}
SEVEN = {
    "hydraulic_ratio": dict(common_window=False, anchored=True, contrast_weight=.1),
    "ratio_independent": dict(common_window=False, anchored=True, contrast_weight=0.),
    "routed_zero_independent": dict(common_window=False, anchored=False, contrast_weight=0.),
    "routed_zero_coupled": dict(common_window=False, anchored=False, contrast_weight=.1),
    "common_window": dict(common_window=True, anchored=False, contrast_weight=0.),
}
EXTERNAL = {"seasonal","additive","catboost","xgboost","tabicl",*EXTRA}


def extra_predict(family, options, x_train, y_train, queries, *, timing=None):
    started = perf_counter()
    fit_seconds = 0.
    if family == "lightgbm":
        from lightgbm import LGBMRegressor
        depth = options["depth"]
        estimator = LGBMRegressor(objective="regression_l1", n_estimators=options["rounds"],
                                  learning_rate=options.get("rate", .05), max_depth=depth, num_leaves=min(31, 2**depth),
                                  deterministic=True, force_col_wise=True, n_jobs=4, verbosity=-1, random_state=42)
    elif family == "extra_trees":
        from sklearn.ensemble import ExtraTreesRegressor
        estimator = ExtraTreesRegressor(n_estimators=options.get("trees", 150), min_samples_leaf=options["leaf"],
                                        max_features=options.get("features", .7), n_jobs=4, random_state=42)
    else:
        from sklearn.linear_model import ElasticNet
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        estimator = make_pipeline(StandardScaler(), ElasticNet(alpha=options["alpha"], l1_ratio=options.get("mix", .5),
                                                               max_iter=100000))
    parts = []
    for target in y_train.reshape(-1, 6).T:
        fit_start = perf_counter()
        estimator.fit(x_train, np.log(target))
        fit_seconds += perf_counter() - fit_start
        raw = estimator.booster_.predict(queries) if family == "lightgbm" else estimator.predict(queries)
        parts.append(np.exp(raw))
    if timing is not None:
        timing.update(fit_seconds=fit_seconds, end_to_end_seconds=perf_counter()-started)
    return np.column_stack(parts).reshape(-1, 3, 2)


def score(pred, obs, scales):
    return (np.abs(pred[:, -1] - obs[:, -1]) / scales).mean()


def scales_for(y):
    return np.maximum(1, np.percentile(y[:, -1], 75, axis=0) - np.percentile(y[:, -1], 25, axis=0))


def freeze(csv_path, out, manifest):
    dates, _, compact, _, y = bench.workload(csv_path, "joint", False)
    expanded = bench.workload(csv_path, "joint", True)[2]
    years = dates[:len(y)].astype("datetime64[Y]").astype(int) + 1970
    rows = []
    with Path("results/development_results/ranking.csv").open(newline="") as stream:
        existing = list(csv.DictReader(stream))
    settings = {r["family"]: json.loads(r["settings"]) for r in existing}
    development = {r["family"]: float(r["score"]) for r in existing}
    for family, grid in EXTRA.items():
        means = []
        for options in grid:
            x = expanded if options["expanded"] else compact
            folds = []
            for year in range(2003, 2007):
                train, test = years < year, years == year
                pred = extra_predict(family, options, x[train], y[train], x[test])
                folds.append(score(pred, y[test], scales_for(y[train])))
                rows.append(dict(family=family, settings=json.dumps(options), year=year, score=folds[-1]))
            means.append(float(np.mean(folds)))
        k = int(np.argmin(means))
        settings[family], development[family] = grid[k], means[k]
    write_rows(out/"additional_development.csv", rows)
    strongest = min(sorted(EXTERNAL), key=development.get)
    record = dict(proposed="hydraulic_ratio", development_challenger=strongest, settings=settings,
                  seven_models=SEVEN, development_scores=development, block_lengths=[14,30,60],
                  source_sha256=bench.CSV_HASH, checkpoint_sha256=bench.CHECKPOINT_HASH)
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)


def predict_reserved(csv_path, checkpoint, out, manifest, *, profile=False):
    record = json.loads(manifest.read_text(encoding="utf-8"))
    dates, flow, compact, query, y = bench.workload(csv_path, "joint", False)
    n = len(y)
    features = {"compact": np.vstack((compact, query))}
    for family in ("calendar","current","expanded"):
        _, _, a, b, _ = bench.workload(csv_path, family, family == "expanded")
        features[family] = np.vstack((a,b))
    predictions, timings = {}, []
    for family, opts in record["settings"].items():
        x = features["expanded" if opts.get("expanded") else family if family in features else "compact"]
        clock = {}
        if family in EXTRA:
            pred = extra_predict(family, opts, x[:n], y, x[n:], timing=clock)
        else:
            if opts.get("hinges") is False:
                x = x[:, :-2]
            pred, _ = predict(family, opts, dates, flow, x, y, checkpoint, timing=clock)
        timings.append(dict(model=family, **clock))
        predictions[family] = pred
        print(f"Predicted {family}", flush=True)
    _, daily, q, temp, inlet, _ = bench.read_daily(csv_path)
    bases = {}
    for common in (False, True):
        ix, bases[common] = transfer_features(daily, q, temp, inlet, common_window=common)
        np.testing.assert_array_equal(daily[ix], dates)
    for family, options in record["seven_models"].items():
        x = bases[options["common_window"]]
        fit_opts = {k:v for k,v in options.items() if k != "common_window"}
        start = perf_counter()
        equations = [fit_transfer(dates[:n], flow[:n], x[:n,:,i], y[:,:,i], **fit_opts) for i in range(2)]
        fit_seconds = perf_counter() - start
        predictions[family] = np.stack([equation.predict(x[n:,:,i]) for i,equation in enumerate(equations)], axis=2)
        timings.append(dict(model=family, fit_seconds=fit_seconds, end_to_end_seconds=perf_counter()-start))
    if any(p.shape != (489,3,2) or not np.isfinite(p).all() or (p <= 0).any() for p in predictions.values()):
        raise ValueError("Expected 489 complete and positive predictions per model.")
    if profile:
        with np.load(out/"holdout_predictions.npz") as saved:
            for family, pred in predictions.items():
                np.testing.assert_allclose(pred, saved[family], rtol=1e-5, atol=1e-6)
        write_rows(out/"training_times.csv", timings)
        return
    np.savez_compressed(out/"holdout_predictions.npz", dates=dates[n:], flow=flow[n:],
                        scales=scales_for(y), **predictions)


def score_reserved(csv_path, out, manifest):
    record = json.loads(manifest.read_text(encoding="utf-8"))
    with np.load(out/"holdout_predictions.npz") as archive:
        dates, flow, scales = (archive[k] for k in ("dates","flow","scales"))
        lookup = {str(date): i for i, date in enumerate(dates)}
        predictions = {k: archive[k] for k in (*record["settings"],*record["seven_models"])}
    obs = np.full((len(dates),3,2), np.nan)
    bench.verify(csv_path, record["source_sha256"])
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            date = str(np.datetime64("1899-12-30") + np.timedelta64(int(row["DateSerial"]), "D"))
            if date in lookup:
                obs[lookup[date],int(row["Stage"])-1] = [float(row[k]) for k in ("BOD5_eff","TSS_eff")]
    if not np.isfinite(obs).all():
        raise ValueError("Incomplete holdout labels.")
    routes = _contrast_operators(dates, flow, np.array([1,2]))
    ranking, by_stage, loss = [], [], {}
    for family, pred in predictions.items():
        err = pred - obs
        loss[family] = (abs(err[:,-1])/scales).mean(axis=1)
        residual = (np.log(pred) - np.log(obs)).reshape(-1,2)
        worst = np.maximum.reduce([abs(route @ residual) for route in routes])
        ranking.append(dict(model=family, score=loss[family].mean(), bod_mae=abs(err[:,-1,0]).mean(),
                            tss_mae=abs(err[:,-1,1]).mean(), edge_error=worst.mean()))
        for s in range(3):
            for i,label in enumerate(("BOD5","TSS")):
                by_stage.append(dict(model=family, stage=s+1, indicator=label, mae=abs(err[:,s,i]).mean(),
                                     bias=err[:,s,i].mean()))
    write_rows(out/"holdout_ranking.csv", sorted(ranking, key=lambda r:r["score"]))
    write_rows(out/"holdout_stages.csv", by_stage)
    proposal = record["proposed"]
    others = [name for name in predictions if name != proposal]
    differences = np.column_stack([loss[proposal] - loss[name] for name in others])
    observed = differences.mean(0)
    # Adjust block_scores' equal-year weighting to the registered date weighting.
    years = dates.astype("datetime64[Y]")
    _, counts = np.unique(years, return_counts=True)
    weights = counts[np.searchsorted(np.unique(years), years)] * len(counts) / len(years)
    intervals = []
    for length in record["block_lengths"]:
        samples = block_scores(differences*weights[:,None], dates, block=length)
        centered = samples - samples.mean(0)
        lo, hi = np.quantile(observed + centered, [.025,.975], axis=0)
        upper = observed + np.quantile((-centered).max(axis=1), .95)
        intervals.extend(dict(comparator=name, block=length, proposed_minus_other=observed[j],
                              lower=lo[j], upper=hi[j], simultaneous_upper=upper[j])
                         for j,name in enumerate(others))
    write_rows(out/"holdout_paired.csv", intervals)
    np.savez_compressed(out/"holdout_observed.npz", dates=dates, observed=obs)


def preceding_day(csv_path, checkpoint, out, manifest):
    """Check the primary comparison and its two closest controls at an earlier input cutoff."""
    record = json.loads(manifest.read_text(encoding="utf-8"))
    dates, flow, x, query, y = bench.workload(csv_path, "joint", True)
    n = len(y)
    has_prior = np.r_[False, np.diff(dates) == np.timedelta64(1, "D")]
    targets = np.flatnonzero(has_prior)
    train = targets[targets < n]
    test = targets[targets >= n]
    labels = y[train]
    challenger = record["development_challenger"]
    settings = record["settings"][challenger]
    design = np.vstack((x, query))[targets-1]
    if not settings.get("expanded"):
        design = design[:, :12]
    if challenger in EXTRA:
        pred = extra_predict(challenger, settings, design[:len(train)], labels, design[len(train):])
    else:
        pred, _ = predict(challenger, settings, dates[targets], flow[targets], design, labels, checkpoint)
    predictions = {challenger: pred}
    _, daily, q, temp, inlet, _ = bench.read_daily(csv_path)
    for family in ("hydraulic_ratio","ratio_independent","common_window"):
        options = record["seven_models"][family]
        ix, predictors = transfer_features(daily, q, temp, inlet, common_window=options["common_window"])
        np.testing.assert_array_equal(daily[ix], dates)
        opts = {k:v for k,v in options.items() if k != "common_window"}
        predictions[family] = np.stack([
            fit_transfer(dates[train], flow[train], predictors[train-1,:,i], labels[:,:,i], **opts)
            .predict(predictors[test-1,:,i]) for i in (0,1)], axis=2)
    if len(test) != 488:
        raise ValueError("Unexpected sample for preceding day comparison.")
    np.savez_compressed(out/"preceding_day_predictions.npz", dates=dates[test], **predictions)
    with np.load(out/"holdout_observed.npz") as archive:
        np.testing.assert_array_equal(archive["dates"][test-n], dates[test])
        obs = archive["observed"][test-n]
    scales = scales_for(y)
    with np.load(out/"holdout_predictions.npz") as same_day:
        write_rows(out/"preceding_day.csv", [
            dict(model=name, n=len(test), score=score(p, obs, scales),
                 same_dates_current_day=score(same_day[name][test-n], obs, scales),
                 bod_mae=abs(p[:,-1,0]-obs[:,-1,0]).mean(), tss_mae=abs(p[:,-1,1]-obs[:,-1,1]).mean())
            for name,p in predictions.items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze","predict","score","preceding-day","profile"))
    parser.add_argument("--csv", type=Path, default=Path("data/raw/ismailia-v1.csv"))
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    proc = psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:4])
    out = Path("results/article")
    out.mkdir(parents=True, exist_ok=True)
    manifest = Path("config/article_models.json")
    if args.phase == "freeze":
        freeze(args.csv, out, manifest)
    elif args.phase in ("predict","profile"):
        predict_reserved(args.csv, args.checkpoint, out, manifest, profile=args.phase == "profile")
    elif args.phase == "score":
        score_reserved(args.csv, out, manifest)
    else:
        preceding_day(args.csv, args.checkpoint, out, manifest)


if __name__ == "__main__":
    main()
