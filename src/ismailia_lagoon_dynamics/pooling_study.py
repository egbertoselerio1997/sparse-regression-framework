"""Select a sparse hydraulic and laboratory-state model at each plant."""

import json
from itertools import product
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .article_evaluation import score, scales_for
from .development import write_rows
from .inlet_departure import arrival_departure
from .mode_study import site_data
from .returned_state import state_design, state_reference

OUT = Path("results/monitoring")


def select(site, dates, x, y, cuts, information="full", operating=False, delays=(6, 1)):
    rows = []
    for n, end in zip(cuts, cuts[1:]):
        mask = dates[n:end] >= dates[n - 1] + np.timedelta64(max(delays), "D")
        ref = state_reference(x[:n], y[:n])
        for horizon in (2.0, 7.0, 45.0) if information != "inlet" else (2.0,):
            opts = dict(horizon=horizon, upstream=False, information=information, delays=delays)
            tr = state_design(dates[:n], x[:n], y[:n], ref, **opts)
            va = state_design(dates[n:end], x[n:end], y[n:end], ref, **opts)
            for pooling, alpha in product(("shared", "partial", "local"), (0.01, 0.04, 0.08, 0.16)):
                fit = tr.fit_pooled(y[:n], alpha, pooling)
                pred = va.predict(fit)
                mae = abs(pred[mask, -1] - y[n:end][mask, -1]).mean(0)
                rows.append(
                    dict(
                        pooling=pooling,
                        horizon=horizon,
                        alpha=alpha,
                        fold=int(n),
                        score=score(pred[mask], y[n:end][mask], scales_for(y[:n])),
                        bod_mae=mae[0],
                        tss_mae=mae[1],
                        terms=int(np.count_nonzero(fit[0])),
                    )
                )
    label = "operating" if operating else information
    write_rows(OUT / f"{site}_{label}_trials.csv", rows)
    groups = {}
    fields = ("pooling", "horizon", "alpha")
    for r in rows:
        groups.setdefault(tuple(r[k] for k in fields), []).append(r["score"])
    best = min(groups, key=lambda k: np.mean(groups[k]))
    print(
        site,
        label,
        [
            (k, round(float(np.mean(groups[k])), 5))
            for k in sorted(groups, key=lambda k: np.mean(groups[k]))[:3]
        ],
        flush=True,
    )
    return dict(zip(fields, best))


def develop():
    OUT.mkdir(exist_ok=True, parents=True)
    choices = {}
    for site in ("holdout", "external"):
        dates, _, x, y, cuts, _ = site_data(site)
        expanded = arrival_departure(site, dates, x)
        choices[site] = {
            info: select(site, dates, expanded, y, cuts, information=info)
            for info in ("full", "own", "inlet")
        }
        choices[site]["operating"] = select(site, dates, x[:, :, 4:8], y, cuts, operating=True)
    (OUT / "selection.json").write_text(json.dumps(choices, indent=2))


def earlier_fold_selection():
    """Score later development folds after choosing each family's setting on earlier folds only."""
    from .tuned_comparison import records

    rows = []
    for site in ("holdout", "external"):
        candidates = {}
        for entry in records(OUT / f"{site}_full_trials.csv"):
            key = (entry["pooling"], entry["horizon"], entry["alpha"])
            candidates.setdefault("hydraulic_assay", {}).setdefault(key, {})[int(entry["fold"])] = float(
                entry["score"]
            )
        for entry in records(OUT / f"{site}_direct_trials.csv"):
            candidates.setdefault(entry["model"], {}).setdefault(entry["settings"], {})[
                int(entry["fold"])
            ] = float(entry["score"])
        for name, configs in candidates.items():
            folds = sorted(next(iter(configs.values())))
            for i, fold in enumerate(folds[1:], 1):
                best = min(configs, key=lambda k: sum(configs[k][earlier] for earlier in folds[:i]))
                rows.append(
                    dict(
                        site=site,
                        model=name,
                        n_train=fold,
                        earlier_folds=i,
                        selected=str(best),
                        score=configs[best][fold],
                    )
                )
    write_rows(OUT / "earlier_fold_selection.csv", rows)


def development_ranking():
    """Combine monitoring-fold scores and evaluate untrained persistence on the same dates."""
    from .assay_update import available_assays
    from .tuned_comparison import records

    baseline = json.loads(Path("results/assay/selection.json").read_text())
    direct = json.loads((OUT / "direct_selection.json").read_text())
    hydraulic = json.loads((OUT / "selection.json").read_text())
    rankings = []
    for site in ("holdout", "external"):
        dates, _, _, y, cuts, _ = site_data(site)
        scores = {
            name: r["validation"]
            for name, r in baseline[site]["models"].items()
            if name not in ("own_assay", "hydraulic_assay")
        }
        scores.update({name: r["validation"] for name, r in direct[site].items()})
        selected = hydraulic[site]["full"]
        trials = records(OUT / f"{site}_full_trials.csv")
        scores["hydraulic_assay"] = np.mean(
            [float(r["score"]) for r in trials if all(str(selected[k]) == r[k] for k in selected)]
        )
        persist = []
        for start, stop in zip(cuts, cuts[1:]):
            val = y[start:stop]
            ix, _ = available_assays(dates[start:stop], (6, 1))
            pred = np.broadcast_to(np.median(y[:start], axis=0), val.shape).copy()
            for j in range(2):
                eligible = ix[:, j] >= 0
                pred[eligible, :, j] = val[ix[eligible, j], :, j]
            mask = dates[start:stop] >= dates[start - 1] + np.timedelta64(6, "D")
            persist.append(score(pred[mask], val[mask], scales_for(y[:start])))
        scores["persistence"] = np.mean(persist)
        for rank, (name, value) in enumerate(sorted(scores.items(), key=lambda item: item[1]), 1):
            rankings.append(dict(site=site, rank=rank, model=name, mean_validation=value))
    write_rows(OUT / "development_ranking.csv", rankings)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        develop()
