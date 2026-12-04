"""Paired diagnostics on saved development predictions, with no refitting."""

import argparse
import csv
import json
from pathlib import Path

from .development import grid, predict, write_rows
from .benchmark_device import CONTROLS, MODELS, workload
from .model import _contrast_operators
import numpy as np
import psutil


def forward_selection(folder):
    """For each later year, select settings using only earlier validation years."""
    with (folder/"fold_scores.csv").open(newline="") as stream:
        folds = list(csv.DictReader(stream))
    results = []
    for family in dict.fromkeys(row["family"] for row in folds):
        configs = {}
        for row in folds:
            if row["family"] == family:
                configs.setdefault(row["settings"], {})[int(row["year"])] = row
        for year in (2004, 2005, 2006):
            scores = {}
            active = {}
            for settings, by_year in configs.items():
                earlier = [row for yr, row in by_year.items() if yr < year]
                scores[settings] = np.mean([float(r["score"]) for r in earlier])
                active[settings] = np.mean([float(r["active"]) for r in earlier])
            winner = min(scores, key=scores.get)
            if family in CONTROLS:
                eligible = [s for s in scores if scores[s] <= 1.01*scores[winner]]
                winner = min(eligible, key=lambda s: (active[s], json.loads(s)["hinges"], scores[s]))
            results.append(configs[winner][year])
    write_rows(folder/"forward_selection.csv", results)


def check_revision(csv_path, folder):
    dates, flow, compact, _, y = workload(csv_path, "joint", False)
    now = workload(csv_path, "current", False)[2][:, :2]
    x = np.column_stack((compact[:, :10], now - compact[:, [0, 3]]))
    years = dates[:len(y)].astype("datetime64[Y]").astype(int) + 1970
    with (folder/"ranking.csv").open(newline="") as stream:
        settings = {r["family"]: json.loads(r["settings"]) for r in csv.DictReader(stream)}
    rows = []
    for family in ("joint", "independent"):
        config = settings[family]
        if config["hinges"]:
            raise ValueError("Revision assumes the selected base equation has ten columns.")
        for year in range(2003, 2007):
            n, end = sum(years < year), sum(years <= year)
            pred, active = predict(family, config, dates[:end], flow[:end], x[:end], y[:n], None)
            error = abs(pred[:, -1] - y[n:end, -1]).mean(0)
            scale = np.maximum(1, np.diff(np.percentile(y[:n, -1], [25,75], axis=0), axis=0)[0])
            rows.append(dict(family=family, year=year, score=(error/scale).mean(),
                             bod_mae=error[0], tss_mae=error[1], active=active))
    write_rows(folder/"revision_check.csv", rows)


def block_scores(loss, dates, draws=4000, block=30):
    """Equal fold weights, fixed segment sizes, contiguous blocks within each segment."""
    rng = np.random.default_rng(42)
    year = dates.astype("datetime64[Y]")
    out = np.zeros((draws, loss.shape[1]))
    for fold in np.unique(year):
        ix = np.flatnonzero(year == fold)
        segments = np.split(ix, np.flatnonzero(np.diff(dates[ix]).astype(int) != 1) + 1)
        for segment in segments:
            length = len(segment)
            width = min(block, length)
            starts = rng.integers(length - width + 1, size=(draws, (length + width-1)//width))
            offset = (starts[:, :, None] + np.arange(width)).reshape(draws, -1)[:, :length]
            # Process one family at a time to bound peak memory.
            for j in range(loss.shape[1]):
                out[:, j] += loss[segment, j][offset].sum(axis=1) / len(ix)
    return out / len(np.unique(year))


def diagnose(csv_path, folder):
    with (folder/"ranking.csv").open(newline="") as stream:
        ranking = list(csv.DictReader(stream))
    families = [r["family"] for r in ranking]
    if len(families) != len(MODELS) or set(families) != set(MODELS):
        raise ValueError("Complete the registered development comparison before drawing conclusions.")
    with (folder/"fold_scores.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    expected = {(family, json.dumps(cfg, sort_keys=True), year)
                for family in families for cfg in grid(family) for year in range(2003, 2007)}
    found = {(r["family"], r["settings"], int(r["year"])) for r in records}
    if found != expected or len(records) != len(expected):
        raise ValueError("Missing or duplicated configuration/fold scores.")
    with np.load(folder/"predictions.npz") as saved:
        dates, y = saved["dates"], saved["observed"]
        preds = {family: saved[family] for family in families}
    all_dates, flow, _, _, training = workload(csv_path, "joint", False)
    all_dates = all_dates[:len(training)]
    flow = flow[:len(training)]
    np.testing.assert_array_equal(dates, all_dates[all_dates >= np.datetime64("2003-01-01")])
    np.testing.assert_array_equal(y, training[all_dates >= np.datetime64("2003-01-01")])
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    losses = np.empty((len(y), len(families)))
    rows = []
    for year in np.unique(years):
        mask = years == year
        train = all_dates < np.datetime64(f"{year}-01-01")
        scales = np.maximum(1, np.diff(np.percentile(training[train, -1], [25, 75], axis=0), axis=0)[0])
        stages = _contrast_operators(dates[mask], flow[np.searchsorted(all_dates, dates[mask])], np.array([1, 2]))
        # A +1 column in each row identifies the downstream stage and date.
        edges = np.asarray(stages[0].argmax(axis=1)).ravel() % 3
        for j, family in enumerate(families):
            err = preds[family][mask] - y[mask]
            losses[mask, j] = (np.abs(err[:, -1]) / scales).mean(axis=1)
            residual = np.log(preds[family][mask]) - np.log(y[mask])
            worst = np.maximum.reduce([np.abs(r @ residual.reshape(-1, 2)) for r in stages])
            for stage in range(3):
                for i, label in enumerate(("BOD5", "TSS")):
                    rows.append(dict(year=year, family=family, stage=stage+1, indicator=label,
                                     mae=np.abs(err[:, stage, i]).mean(), bias=err[:, stage, i].mean(),
                                     n=len(err), edges=sum(edges == stage),
                                     worst_log_contrast=worst[edges == stage, i].mean() if stage else ""))
    write_rows(folder/"diagnostics.csv", rows)
    actual = np.mean([losses[years == yr].mean(0) for yr in np.unique(years)], axis=0)
    np.testing.assert_allclose(actual, [float(r["score"]) for r in ranking], atol=1e-10, rtol=0)
    # Center the bootstrap deviations on their resampled mean to account for
    # endpoint underrepresentation in ordinary (noncircular) moving blocks.
    index = families.index("joint")
    deltas = losses[:, index, None] - losses
    observed = np.mean([deltas[years == year].mean(0) for year in np.unique(years)], axis=0)
    samples = block_scores(deltas, dates)
    bounds = np.quantile(observed + samples - samples.mean(0), [0.025, 0.975], axis=0)
    write_rows(folder/"paired_differences.csv", [
        dict(comparator=family, joint_minus_comparator=observed[j], lower=bounds[0,j], upper=bounds[1,j])
        for j, family in enumerate(families)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/development_results"))
    args = parser.parse_args()
    proc = psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:4])
    diagnose(args.csv, args.output)
    check_revision(args.csv, args.output)
    forward_selection(args.output)
