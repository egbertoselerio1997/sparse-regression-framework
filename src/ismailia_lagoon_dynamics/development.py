"""Four expanding-window development folds; the data loader exposes only 2000–06 labels."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
from time import perf_counter

from . import benchmark_device as bench
import numpy as np
import psutil

from . import model


def grid(family):
    if family in bench.CONTROLS:
        weights = (0,) if family == "independent" else (0.1, 0.5, 1)
        for hinges, penalty, weight in product((False, True), (0.001, 0.005, 0.02), weights):
            yield dict(hinges=hinges, penalty=penalty, contrast_weight=weight)
    elif family in ("xgboost", "catboost"):
        for expanded, depth, rounds in product((False, True), (3, 6), (150, 300)):
            yield dict(expanded=expanded, depth=depth, rounds=rounds)
    elif family == "additive":
        yield from (dict(alpha=a) for a in (0.1, 1, 10))
    else:
        yield {}


def predict(family, config, dates, flow, x, y_train, checkpoint, *, timing=None):
    started = perf_counter()
    fit_seconds = 0.
    n = len(y_train)
    if family in bench.CONTROLS:
        pred, active = [], 0
        for indicator in range(2):
            fit_start = perf_counter()
            fitted = model.fit(dates[:n], flow[:n], x[:n], y_train[:, :, indicator],
                               penalty=config["penalty"], contrast_weight=config["contrast_weight"],
                               active_counts={"one": (1,), "two": (2,)}.get(family, (1, 2)),
                               contrast_mode=family if family in ("midpoint", "disagreement", "same_day") else "worst")
            fit_seconds += perf_counter() - fit_start
            active += np.count_nonzero(np.abs(fitted.slopes[-1]) > 1e-9)
            pred.append(fitted.predict(x[n:]))
        result = np.stack(pred, axis=2), active
        if timing is not None:
            timing.update(fit_seconds=fit_seconds, end_to_end_seconds=perf_counter()-started)
        return result
    if family == "seasonal":
        months = dates.astype("datetime64[M]").astype(int) % 12
        radius = config.get("month_radius", 0)
        month_distance = abs(months[:n, None] - np.arange(12))
        membership = np.minimum(month_distance, 12 - month_distance) <= radius
        medians = np.array([np.median(y_train[keep], axis=0) for keep in membership.T])
        if timing is not None:
            timing.update(fit_seconds=perf_counter()-started, end_to_end_seconds=perf_counter()-started)
        return medians[months[n:]], 0
    options = {k: v for k, v in config.items() if k != "expanded"}
    estimator = bench.make_estimator(family, checkpoint, **options)
    pred = []
    for target in y_train.reshape(n, 6).T:
        fit_start = perf_counter()
        estimator.fit(x[:n], np.log(target))
        fit_seconds += perf_counter() - fit_start
        kw = {"output_type": "median"} if family == "tabicl" else {}
        pred.append(np.exp(estimator.predict(x[n:], **kw)))
    if timing is not None:
        timing.update(fit_seconds=fit_seconds, end_to_end_seconds=perf_counter()-started)
    return np.column_stack(pred).reshape(-1, 3, 2), 0


def write_rows(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def compare(args):
    process = psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:4])
    dates, flow, x, _, y = bench.workload(args.csv, "joint", False)
    dates, flow = dates[:len(y)], flow[:len(y)]
    features = {"compact": x}
    for name in ("calendar", "current", "expanded"):
        features[name] = bench.workload(args.csv, name, name == "expanded")[2]
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    folds = [(year, sum(years < year), sum(years <= year)) for year in range(2003, 2007)]
    assert [int(end-start) for _, start, end in folds] == [365, 305, 243, 120]
    args.output.mkdir(exist_ok=True, parents=True)
    rows, ranking = [], []
    oof = dict(dates=dates[years >= 2003], observed=y[years >= 2003])
    completed = set()
    if args.resume:
        with (args.output/"ranking.csv").open(newline="") as stream:
            ranking = list(csv.DictReader(stream))
        with (args.output/"fold_scores.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        with np.load(args.output/"predictions.npz") as saved:
            np.testing.assert_array_equal(saved["dates"], oof["dates"])
            np.testing.assert_array_equal(saved["observed"], oof["observed"])
            for r in ranking:
                family = r["family"]
                if family in saved and sum(s["family"] == family for s in rows) == 4*len(list(grid(family))):
                    oof[family] = saved[family]
                    completed.add(family)
        ranking = [r for r in ranking if r["family"] in completed]
        rows = [r for r in rows if r["family"] in completed]
    for family in args.families:
        if family in completed:
            continue
        candidates = []
        for config in grid(family):
            name = "expanded" if config.get("expanded") else family
            inputs = features.get(name, x)
            if config.get("hinges") is False:
                inputs = inputs[:, :-2]
            metrics, preds = [], []
            for year, n, end in folds:
                pred, active = predict(family, config, dates[:end], flow[:end], inputs[:end], y[:n], args.checkpoint)
                if pred.shape != (end-n, 3, 2) or not np.isfinite(pred).all():
                    raise ValueError(f"Invalid predictions for {family} in {year}")
                error = pred[:, -1] - y[n:end, -1]
                mae = np.abs(error).mean(axis=0)
                scale = np.maximum(1, np.diff(np.percentile(y[:n, -1], [25, 75], axis=0), axis=0)[0])
                row = dict(family=family, settings=json.dumps(config, sort_keys=True), year=year,
                           n_train=n, n_val=end-n, score=np.mean(mae/scale), bod_mae=mae[0],
                           tss_mae=mae[1], bod_iqr=scale[0], tss_iqr=scale[1], active=active)
                metrics.append(row)
                rows.append(row)
                preds.append(pred)
            summary = dict(family=family, settings=metrics[0]["settings"])
            for field in ("score", "bod_mae", "tss_mae", "active"):
                summary[field] = np.mean([r[field] for r in metrics])
            candidates.append((summary, np.concatenate(preds)))
        best = min(r["score"] for r, _ in candidates)
        if family in bench.CONTROLS:
            eligible = [(r, p) for r, p in candidates if r["score"] <= 1.01*best]
            selected, predictions = min(eligible, key=lambda item: (item[0]["active"],
                                        json.loads(item[0]["settings"])["hinges"], item[0]["score"]))
        else:
            selected, predictions = min(candidates, key=lambda item: item[0]["score"])
        ranking.append(selected)
        oof[family] = predictions
        write_rows(args.output/"fold_scores.csv", rows)
        write_rows(args.output/"ranking.csv", sorted(ranking, key=lambda r: float(r["score"])))
        with (args.output/"predictions.tmp").open("wb") as stream:
            np.savez_compressed(stream, **oof)
        (args.output/"predictions.tmp").replace(args.output/"predictions.npz")
        print(f"{family}: {selected}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/development_results"))
    parser.add_argument("--resume", action="store_true", help="Use previously completed families in this output directory.")
    parser.add_argument("--families", nargs="+", choices=bench.MODELS,
                        default=("joint", "independent", "current", "seasonal", "additive",
                                 "calendar", "one", "two", "midpoint", "same_day", "disagreement",
                                 "xgboost", "catboost", "tabicl"))
    compare(parser.parse_args())
