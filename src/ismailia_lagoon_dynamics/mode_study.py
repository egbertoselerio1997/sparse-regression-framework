"""Screen inlet response coordinates on chronological development folds."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import psutil

from . import benchmark_device as bench, external_case as urban
from .article_evaluation import scales_for, score
from .development import write_rows
from .model import transfer_features
from .response_modes import fit_modes, hydraulic_design
from .tuned_comparison import RAW

OUT = Path("results/response_modes")
TREES = ("catboost", "extra_trees", "xgboost")
EXTRA = ("lightgbm", "additive", "elastic_net", "seasonal", "tabicl")


def site_data(prefix):
    if prefix == "holdout":
        dates, flow, _, _, y = bench.workload(RAW, "joint", False)
        _, daily, q, temp, inlet, _ = bench.read_daily(RAW)
        ix, routed = transfer_features(daily, q, temp, inlet)
        np.testing.assert_array_equal(daily[ix], dates)
        cuts = np.arange("2003", "2008", dtype="datetime64[Y]")
        volumes = (225360, 225150)
    else:
        dates, flow, y, routed, _, _, nominal = urban.load(Path("data/external/water-treatment.data"))
        cuts = np.array(["1990-09-01", "1991-01-01", "1991-05-01"], dtype="datetime64[D]")
        volumes = urban.AGES[1:] * nominal
    indices = np.searchsorted(dates, cuts)
    return dates, flow, hydraulic_design(routed), y[: indices[-1]], indices, volumes


def develop():
    trials = []
    for prefix in ("holdout", "external"):
        dates, _, x, y, indices, _ = site_data(prefix)
        for coordinate, response, bounded, alpha in product(
            ("axes", "modes", "leading"), ("log", "level"), (False, True), (0.02, 0.08, 0.2)
        ):
            settings = dict(coordinate=coordinate, response=response, bounded=bounded, alpha=alpha)
            for start, stop in zip(indices, indices[1:]):
                eq = fit_modes(x[:start], y[:start], **settings)
                pred = eq.predict(x[start:stop])
                mae = abs(pred[:, -1] - y[start:stop, -1]).mean(0)
                trials.append(
                    dict(
                        site=prefix,
                        **settings,
                        start=str(dates[start]),
                        n_train=start,
                        n_val=stop - start,
                        score=score(pred, y[start:stop], scales_for(y[:start])),
                        bod_mae=mae[0],
                        tss_mae=mae[1],
                        slopes=np.count_nonzero(eq.mode_slopes),
                    )
                )
    write_rows(OUT / "development.csv", trials)
    # Site-specific settings, equal fold weights. The coordinate restriction is a calibration choice.
    selections = {}
    for prefix in ("holdout", "external"):
        groups = {}
        for r in trials:
            if r["site"] == prefix:
                key = tuple(r[k] for k in ("coordinate", "response", "bounded", "alpha"))
                groups.setdefault(key, []).append(r["score"])
        best = min(groups, key=lambda k: np.mean(groups[k]))
        selections[prefix] = dict(zip(("coordinate", "response", "bounded", "alpha"), best))
        print(
            prefix,
            [
                (k, round(float(np.mean(groups[k])), 4))
                for k in sorted(groups, key=lambda k: np.mean(groups[k]))[:6]
            ],
        )
    (OUT / "selection.json").write_text(json.dumps(selections, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["develop"])
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:4])
    develop()
