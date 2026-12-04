"""Transfer check using the UCI urban wastewater treatment plant archive."""

import csv
import argparse
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

from .article_evaluation import extra_predict, scales_for, score
from .development import predict, write_rows
from .model import _contrast_operators, fit_transfer
import numpy as np
import psutil


# Nominal days per segment. The archive does not report installed volumes.
AGES = np.array([.125, .25, .25])
CUTOFF = np.datetime64("1991-05-01")
FIRST_VALIDATION = np.datetime64("1990-09-01")
SPARSE = (
    ("hydraulic_ratio", True, .1),
    ("ratio_independent", True, 0.),
    ("common_window", False, 0.),
)


def fit_sparse(name, anchored, gamma, dates, flow, y, routed, common, train, nominal):
    basis = common if name == "common_window" else routed
    return [fit_transfer(dates[train], flow[train], basis[train,:,i], y[train,:,i],
                         anchored=anchored, contrast_weight=gamma, edge_volumes=AGES[1:]*nominal)
            for i in range(2)], basis[~train]


def predict_sparse(equations, basis):
    return np.stack([equation.predict(basis[:,:,i]) for i, equation in enumerate(equations)], axis=2)


def load(path):
    with path.open(newline="") as stream:
        records = [(datetime.strptime(r[0][2:], "%d/%m/%y").date(),
                    [float(v) if v != "?" else np.nan for v in r[1:]])
                   for r in csv.reader(stream) if r]
    records.sort(key=lambda item: item[0])
    dates = np.array([d for d, _ in records], dtype="datetime64[D]")
    values = np.array([v for _, v in records])
    flow = values[:,0]
    inlet = values[:,[3,5]]
    response = values[:,[10,11,16,18,23,25]].reshape(-1,3,2)
    basis_flow = flow[(dates < FIRST_VALIDATION) & np.isfinite(flow) & (flow > 0)]
    nominal = np.median(basis_flow)
    grid = np.array([0., .25, .50, .75, 1., 1.4])
    arrivals = np.maximum(0, np.cumsum(AGES)[:,None,None]*np.array([1,2])[None,:,None]
                          + np.array([-.125,0,.125]))
    rows, routed, common, tabular = [], [], [], []
    for t in range(2, len(dates)):
        hist, q = inlet[t-2:t+1], flow[t-2:t+1]
        if (dates[t]-dates[t-2]).astype(int) != 2 or not np.all(np.isfinite(hist) & (hist>0)):
            continue
        if not np.all(np.isfinite(q) & (q>0)) or not np.all(np.isfinite(response[t]) & (response[t]>0)):
            continue
        age = np.r_[0, np.cumsum(q[:0:-1])/nominal]
        if age[-1] < grid[-1]:
            continue
        phase = 2*np.pi*(dates[t]-dates[t].astype("datetime64[Y]")).astype(int)/365.25
        logq = np.log(q/nominal)
        operating = [logq[-1]-logq.mean(), 0., np.sin(phase), np.cos(phase)]
        by_analyte, by_common, tree = [], [], []
        for analyte in range(2):
            series = np.log(hist[::-1,analyte])
            lagged = np.interp(grid, age, series)
            recent, middle, older = lagged[:2].mean(), lagged[2:4].mean(), lagged[4:].mean()
            arrival = np.interp(arrivals, age, series).mean((1,2))
            for anchor, output in ((arrival,by_analyte),(np.full(3,middle),by_common)):
                stage = np.broadcast_to(operating,(3,4))
                output.append(np.column_stack((anchor,recent-anchor,older-anchor,stage)))
            tree.extend(lagged)
        rows.append(t)
        routed.append(np.stack(by_analyte,axis=1))
        common.append(np.stack(by_common,axis=1))
        tabular.append([*tree,logq[-1],operating[0],*operating[-2:]])
    return dates[rows], flow[rows], response[rows], np.array(routed), np.array(common), np.array(tabular), nominal


def run():
    proc = psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:4])
    d,q,y,routed,common,x,nominal = load(Path("data/external/water-treatment.data"))
    train = d < CUTOFF
    out = Path("results/article")
    out.mkdir(exist_ok=True, parents=True)
    metrics, configs, forecasts = [], {}, {}
    for name, anchored, gamma in SPARSE:
        forecasts[name] = predict_sparse(*fit_sparse(name, anchored, gamma, d, q, y, routed, common,
                                                     train, nominal))
    folds = [FIRST_VALIDATION, np.datetime64("1991-01-01"), CUTOFF]
    for name in ("catboost","xgboost","extra_trees"):
        grid = ([dict(leaf=k) for k in (5,15,30)] if name == "extra_trees" else
                [dict(depth=depth, rounds=rounds) for depth in (3,6) for rounds in (150,300)])
        def check(options, tr, val):
            if name == "extra_trees":
                return extra_predict(name, options, x[tr], y[tr], x[val])
            keep = tr | val
            return predict(name, options, d[keep], q[keep], x[keep], y[tr], None)[0]
        for options in grid:
            for start, end in zip(folds[:-1],folds[1:]):
                tr,val = d<start, (d>=start)&(d<end)
                pred = check(options,tr,val)
                metrics.append(dict(model=name,settings=json.dumps(options),fold_start=str(start),
                                    n_train=tr.sum(),n_validation=val.sum(),
                                    score=score(pred,y[val],scales_for(y[tr]))))
        chosen = min(grid,key=lambda opts: np.mean([r["score"] for r in metrics
                     if r["model"]==name and r["settings"]==json.dumps(opts)]))
        configs[name] = chosen
        forecasts[name] = check(chosen,train,~train)
    routes = _contrast_operators(d[~train],q[~train],np.array([1,2]),edge_volumes=AGES[1:]*nominal)
    results = []
    for name, pred in forecasts.items():
        obs=y[~train]
        mae=np.abs(pred[:,-1]-obs[:,-1]).mean(axis=0)
        err=(np.log(pred)-np.log(obs)).reshape(-1,2)
        contrast=np.maximum.reduce([abs(a@err) for a in routes])
        results.append(dict(model=name,n_train=train.sum(),n_test=(~train).sum(),
                            score=score(pred,obs,scales_for(y[train])),bod_mae=mae[0],tss_mae=mae[1],
                            contrast=contrast.mean(),edge_pairs=len(contrast)))
    write_rows(out/"external_scores.csv",sorted(results,key=lambda row:row["score"]))
    write_rows(out/"external_tuning.csv",metrics)
    (out/"external_settings.json").write_text(json.dumps(dict(nominal_flow=nominal,cutoff=str(CUTOFF),
                      first_test=str(d[~train][0]),last_test=str(d[-1]),comparators=configs),indent=2))
    np.savez_compressed(out/"external_predictions.npz",dates=d[~train],observed=y[~train],**forecasts)


def profile_and_assess():
    """Time the frozen fits and compare their archived errors on calendar blocks."""
    proc = psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:4])
    d, q, y, routed, common, x, nominal = load(Path("data/external/water-treatment.data"))
    train = d < CUTOFF
    out = Path("results/article")
    settings = json.loads((out/"external_settings.json").read_text())
    with np.load(out/"external_predictions.npz") as archive:
        np.testing.assert_array_equal(d[~train], archive["dates"])
        np.testing.assert_array_equal(y[~train], archive["observed"])
        predictions = {name:archive[name] for name in archive.files if name not in ("dates","observed")}
    timings = []
    for name, anchored, gamma in SPARSE:
        started = perf_counter()
        equations, queries = fit_sparse(name, anchored, gamma, d, q, y, routed, common, train, nominal)
        fitted = perf_counter()
        pred = predict_sparse(equations, queries)
        timings.append(dict(model=name, fit_seconds=fitted-started, end_to_end_seconds=perf_counter()-started))
        np.testing.assert_allclose(pred,predictions[name],rtol=1e-6,atol=1e-8)
    for name, options in settings["comparators"].items():
        timing = {}
        if name == "extra_trees":
            pred = extra_predict(name, options, x[train], y[train], x[~train], timing=timing)
        else:
            pred, _ = predict(name, options, d, q, x, y[train], None, timing=timing)
        timings.append(dict(model=name, **timing))
        np.testing.assert_allclose(pred,predictions[name],rtol=1e-6,atol=1e-8)
    write_rows(out/"external_training_times.csv",timings)

    paired_intervals(out, d[~train], y[~train], scales_for(y[train]), predictions)


def paired_intervals(out, dates, observed, scales, predictions, reference="hydraulic_ratio"):
    loss = {name:(abs(pred[:,-1]-observed[:,-1])/scales).mean(1) for name,pred in predictions.items()}
    others = [name for name in loss if name != reference]
    differences = np.column_stack([loss[reference]-loss[name] for name in others])
    week = (dates-dates[0]).astype(int)//7
    sums = np.zeros((week.max()+1,len(others)))
    np.add.at(sums,week,differences)
    counts = np.bincount(week)
    observed = differences.mean(0)
    rng = np.random.default_rng(42)
    intervals = []
    for width in (1,2,4):
        starts = rng.integers(len(counts)-width+1,size=(4000,(len(counts)+width-1)//width))
        samples = (starts[:,:,None]+np.arange(width)).reshape(4000,-1)[:,:len(counts)]
        boot = sums[samples].sum(1)/counts[samples].sum(1)[:,None]
        lo, hi = np.quantile(observed + boot - boot.mean(0),[.025,.975],axis=0)
        intervals.extend(dict(comparator=name, block_weeks=width, proposed_minus_other=observed[j],
                              lower=lo[j], upper=hi[j]) for j,name in enumerate(others))
    write_rows(out/"external_paired.csv",intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true", help="Profile and assess the archived test predictions.")
    args = parser.parse_args()
    if args.profile:
        profile_and_assess()
    else:
        run()
