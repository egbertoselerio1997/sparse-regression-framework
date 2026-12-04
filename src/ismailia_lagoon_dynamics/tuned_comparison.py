"""Chronological model selection. Retain the original experiment in results/article."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from . import benchmark_device as bench, external_case as urban
from .article_evaluation import extra_predict, scales_for, score, score_reserved
from .development import predict, write_rows
from .model import fit_transfer, transfer_features, _contrast_operators

BASE = Path("results/article")
OUT = Path("results/tuned")
RAW = Path("data/raw/ismailia-v1.csv")
PENALTIES = (.005, .02, .08)
WEIGHTS = (.025, .1, .4)


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def comparator_grids(ismailia):
    menus = (False, True) if ismailia else (False,)
    boosting = [
        dict(depth=depth, rounds=rounds, rate=rate, expanded=expanded)
        for (depth, rounds), rate, expanded in product(
            ((2, 150), (3, 150), (3, 300), (6, 150), (6, 300)), (.025, .05, .1), menus
        )
    ]
    grids = {name: boosting for name in ("catboost", "xgboost")}
    grids["extra_trees"] = [
        dict(leaf=leaf, trees=trees, features=features, expanded=expanded)
        for leaf, (trees, features), expanded in product(
            (2, 5, 15, 30, 50), ((150, .7), (300, 1.)), menus
        )
    ]
    if ismailia:
        grids["lightgbm"] = boosting
        grids["additive"] = [
            dict(alpha=alpha, knots=knots) for alpha, knots in product((.1, 1., 10., 100.), (3, 5, 7))
        ]
        grids["elastic_net"] = [
            dict(alpha=alpha, mix=mix, expanded=expanded)
            for alpha, mix, expanded in product((.001, .01, .1, 1.), (.1, .5, .9), menus)
        ]
        grids["seasonal"] = [dict(month_radius=radius) for radius in (0, 1, 2)]
    return grids


def tune_comparators(grids, dates, flow, y, inputs, indices, prefix, predictions, times):
    trials = []
    selected = []
    for name, grid in grids.items():
        print(f"{prefix}: tuning {name} ({len(grid)} candidates)", flush=True)

        def predict_fold(options, start, stop, timing=None):
            x = inputs[options.get("expanded", False)]
            if name in ("lightgbm", "extra_trees", "elastic_net"):
                return extra_predict(name, options, x[:start], y[:start], x[start:stop], timing=timing)
            return predict(name, options, dates[:stop], flow[:stop], x[:stop], y[:start], None, timing=timing)[0]

        scores = []
        for options in grid:
            fold_scores = []
            for start, stop in zip(indices, indices[1:]):
                estimate = predict_fold(options, start, stop)
                error = score(estimate, y[start:stop], scales_for(y[:start]))
                fold_scores.append(error)
                trials.append(dict(model=name, settings=json.dumps(options), n_train=start,
                                   n_val=stop-start, score=error))
            scores.append(float(np.mean(fold_scores)))
        winner = int(np.argmin(scores))
        options = grid[winner]
        selected.append(dict(model=name, settings=json.dumps(options), validation=scores[winner]))
        timing = {}
        predictions[name] = predict_fold(options, indices[-1], len(dates), timing)
        times[name] = dict(model=name, **timing)
    return trials, selected


def run(site, checkpoint):
    egypt = site == "Ismailia"
    if egypt:
        d, q, compact, query, y = bench.workload(RAW, "joint", False)
        _, _, expanded, expanded_query, _ = bench.workload(RAW, "joint", True)
        inputs = {False: np.vstack((compact, query)), True: np.vstack((expanded, expanded_query))}
        _, daily, flow, temp, inlet, _ = bench.read_daily(RAW)
        routed, common = [transfer_features(daily, flow, temp, inlet, common_window=c)[1]
                          for c in (False, True)]
        cuts = [f"{yr}-01-01" for yr in range(2003, 2008)]
        volumes = (225360, 225150)
    else:
        d, q, y, routed, common, predictors, nominal = urban.load(Path("data/external/water-treatment.data"))
        inputs = {False: predictors}
        cuts = ["1990-09-01","1991-01-01","1991-05-01"]
        volumes = urban.AGES[1:]*nominal
    indices = np.searchsorted(d, np.array(cuts, dtype="datetime64[D]"))
    n = indices[-1]
    if egypt:
        assert n == len(y)
    prefix = "holdout" if egypt else "external"
    with np.load(BASE/f"{prefix}_predictions.npz") as archive:
        predictions = dict(archive)
    np.testing.assert_array_equal(d[n:], predictions["dates"])
    timing_file = "training_times.csv" if egypt else "external_training_times.csv"
    times = {row["model"]: row for row in records(BASE/timing_file)}
    trials, chosen, elasticities = [], [], []
    for name, anchored, joint in urban.SPARSE:
        basis = common if name == "common_window" else routed

        def fit(start, stop, penalty, weight):
            tick = perf_counter()
            eq = [fit_transfer(d[:start], q[:start], basis[:start,:,i], y[:start,:,i],
                               penalty=penalty, contrast_weight=weight, anchored=anchored,
                               edge_volumes=volumes) for i in range(2)]
            fitted = perf_counter()
            pred = urban.predict_sparse(eq, basis[start:stop])
            timing = dict(model=name, fit_seconds=fitted-tick, end_to_end_seconds=perf_counter()-tick)
            return pred, timing, eq[1].slopes[-1,0]

        candidates = []
        for penalty, weight in product(PENALTIES, WEIGHTS if joint else (0.,)):
            scores = []
            for start, stop in zip(indices, indices[1:]):
                pred, _, _ = fit(start,stop,penalty,weight)
                scores.append(score(pred,y[start:stop],scales_for(y[:start])))
                trials.append(dict(model=name, penalty=penalty, weight=weight, members="", n_train=start,
                                   n_val=stop-start, score=scores[-1]))
            candidates.append((np.mean(scores), penalty, weight))
        best, penalty, weight = min(candidates)
        predictions[name], times[name], elasticity = fit(n,len(d),penalty,weight)
        elasticities.append(dict(model=name, solids_elasticity=elasticity,
                                 solids_percent_change=100*np.expm1(np.log1p(.1)*elasticity)))
        if joint:
            matched, _, _ = fit(n,len(d),penalty,0.)
            joint_penalty = penalty
        chosen.append(dict(model=name, penalty=penalty, weight=weight, members="", validation=best))
    if egypt:
        prior = [r for r in records(Path("results/development_results/fold_scores.csv")) if r["family"]=="tabicl"]
        ensemble = {}
        for members in (1,8):
            scores = []
            for start,stop in zip(indices,indices[1:]):
                if members == 8:
                    scores.append(float(next(r["score"] for r in prior if int(r["n_train"])==start)))
                else:
                    pred,_ = predict("tabicl",dict(members=members),d[:stop],q[:stop],compact[:stop],y[:start],checkpoint)
                    scores.append(score(pred,y[start:stop],scales_for(y[:start])))
                trials.append(dict(model="tabicl",penalty="",weight="",members=members,n_train=start,n_val=stop-start,score=scores[-1]))
            ensemble[members] = np.mean(scores)
        members = min(ensemble,key=ensemble.get)
        chosen.append(dict(model="tabicl",penalty="",weight="",members=members,validation=ensemble[members]))
        if members != 8:
            timing = {}
            predictions["tabicl"],_ = predict("tabicl",dict(members=members),d,q,np.vstack((compact,query)),y,checkpoint,timing=timing)
            times["tabicl"] = dict(model="tabicl",**timing)
    comparator_trials, comparator_selected = tune_comparators(
        comparator_grids(egypt), d, q, y, inputs, indices, prefix, predictions, times
    )
    write_rows(OUT/f"{prefix}_comparator_trials.csv", comparator_trials)
    write_rows(OUT/f"{prefix}_comparator_selected.csv", comparator_selected)
    write_rows(OUT/f"{prefix}_trials.csv",trials)
    write_rows(OUT/f"{prefix}_selected.csv",chosen)
    np.savez_compressed(OUT/f"{prefix}_predictions.npz",**predictions)
    write_rows(OUT/timing_file,list(times.values()))
    write_rows(OUT/f"{prefix}_elasticities.csv", elasticities)
    if egypt:
        score_reserved(RAW,OUT,Path("config/article_models.json"))
    else:
        obs = y[n:]
        urban.paired_intervals(OUT, d[n:], obs, scales_for(y[:n]),
                              {k:v for k,v in predictions.items() if k not in ("dates","observed")})
        routes = _contrast_operators(d[n:],q[n:],np.array([1,2]),edge_volumes=volumes)
        rows = []
        for name, pred in predictions.items():
            if name in ("dates","observed"):
                continue
            mae = abs(pred[:,-1]-obs[:,-1]).mean(0)
            residual = (np.log(pred)-np.log(obs)).reshape(-1,2)
            worst = np.maximum.reduce([abs(route@residual) for route in routes])
            rows.append(dict(model=name,score=score(pred,obs,scales_for(y[:n])),bod_mae=mae[0],
                             tss_mae=mae[1],contrast=worst.mean(),edge_pairs=len(worst)))
        write_rows(OUT/"external_scores.csv",sorted(rows,key=lambda row:row["score"]))
    if egypt:
        with np.load(OUT/"holdout_observed.npz") as archive:
            obs = archive["observed"]
        routes = _contrast_operators(d[n:],q[n:],np.array([1,2]),edge_volumes=volumes)
    matched_rows = []
    for name,pred in (("independent_at_joint_penalty",matched),("hydraulic_ratio",predictions["hydraulic_ratio"])):
        residual = (np.log(pred)-np.log(obs)).reshape(-1,2)
        contrast = np.maximum.reduce([abs(route @ residual) for route in routes]).mean()
        matched_rows.append(dict(model=name, penalty=joint_penalty,
                                 score=score(pred,obs,scales_for(y[:n])), contrast=contrast))
    write_rows(OUT/f"{prefix}_matched.csv",matched_rows)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    args = parser.parse_args()
    proc = psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:4])
    OUT.mkdir(exist_ok=True)
    for site in ("UCI","Ismailia"):
        run(site,args.checkpoint)
