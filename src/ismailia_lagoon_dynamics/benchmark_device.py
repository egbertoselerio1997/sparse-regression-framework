"""Size one six-output benchmark job on Windows without scoring any outlets."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "4"

import numpy as np
import psutil

from . import model


CSV_HASH = "4bffb4eff5377fddaa261dc6946c9bcccef85d73034ff2231c507246db83a66e"
CHECKPOINT_HASH = "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
CONTROLS = ("joint", "independent", "one", "two", "midpoint", "disagreement",
            "same_day", "calendar", "current")
MODELS = (*CONTROLS, "seasonal", "additive", "xgboost", "catboost", "tabicl")


def verify(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {path}")


def read_daily(path):
    verify(path, CSV_HASH)
    daily = {}
    training_labels = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            day = int(row["DateSerial"])
            daily[day] = [float(row[k]) for k in ("Flow", "Temp", "BOD5_inf", "TSS_inf")]
            if int(row["Year"]) <= 2006:
                targets = training_labels.setdefault(day, np.full((3, 2), np.nan))
                targets[int(row["Stage"]) - 1] = [float(row[k]) for k in ("BOD5_eff", "TSS_eff")]
    days = np.array(sorted(daily))
    dates = np.datetime64("1899-12-30") + days.astype("timedelta64[D]")
    flow, temp, *inlet_columns = np.array([daily[d] for d in days]).T
    inlet = np.column_stack(inlet_columns)
    return days, dates, flow, temp, inlet, training_labels


def workload(path, family, expanded, *, arrival=False, flow_departure=False):
    days, dates, flow, temp, inlet, training_labels = read_daily(path)
    rows, x = model.inlet_features(dates, flow, temp, inlet, hinges=True, calendar=family == "calendar",
                                  arrival=arrival, flow_departure=flow_departure)
    if family == "current":
        x = np.column_stack((np.log(inlet[rows]), x[:, 6:]))
    if expanded:
        _, fixed = model.inlet_features(dates, flow, temp, inlet, calendar=True)
        raw = np.log(inlet[rows[:, None] - np.arange(31)]).reshape(len(rows), -1)
        x = np.column_stack((x, fixed[:, :6], raw))
    train_days = days[rows][dates[rows] < np.datetime64("2007-01-01")]
    n = len(train_days)
    y = np.array([training_labels[d] for d in train_days])
    if (n, len(rows)-n) != (2068, 489) or not np.isfinite(y).all():
        raise ValueError("Unexpected development or query sample.")
    return dates[rows], flow[rows], x[:n], x[n:], y


def make_estimator(family, checkpoint=None, *, depth=6, rounds=300, alpha=1, members=8, rate=.05, knots=5):
    if family == "additive":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import SplineTransformer, StandardScaler
        estimator = make_pipeline(SplineTransformer(n_knots=knots, degree=3, include_bias=False),
                                  StandardScaler(), Ridge(alpha=alpha))
    elif family == "catboost":
        from catboost import CatBoostRegressor
        estimator = CatBoostRegressor(iterations=rounds, depth=depth, learning_rate=rate, loss_function="MAE",
                                      thread_count=4, task_type="CPU", allow_writing_files=False,
                                      random_seed=42, verbose=False)
    elif family == "xgboost":
        from xgboost import XGBRegressor
        estimator = XGBRegressor(n_estimators=rounds, max_depth=depth, learning_rate=rate,
                                 objective="reg:absoluteerror", tree_method="hist", device="cpu",
                                 n_jobs=4, random_state=42)
    elif family == "tabicl":
        from tabicl import TabICLRegressor
        if checkpoint is None:
            raise ValueError("Supply the pinned TabICLv2 checkpoint.")
        verify(checkpoint, CHECKPOINT_HASH)
        estimator = TabICLRegressor(n_estimators=members, batch_size=1, device="cpu", use_amp=False,
                                    use_fa3=False, n_jobs=4, random_state=42, model_path=checkpoint,
                                    allow_auto_download=False)
    else:
        raise ValueError(f"No estimator factory for {family}.")
    return estimator


def run(args):
    family = args.family
    proc = psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:4])
    if args.expanded and family not in ("catboost", "xgboost"):
        raise ValueError("The expanded feature menu is for the boosting models.")
    dates, flow, x, queries, y = workload(args.csv, family, args.expanded)
    n = len(x)
    if family not in (*CONTROLS, "seasonal"):
        estimator = make_estimator(family, args.checkpoint)
    started = perf_counter()
    if family in CONTROLS:
        preds = []
        for indicator in range(2):
            fitted = model.fit(dates[:n], flow[:n], x, y[:, :, indicator], penalty=0.005,
                               contrast_weight=0 if family == "independent" else 0.5,
                               active_counts={"one": (1,), "two": (2,)}.get(family, (1, 2)),
                               contrast_mode=family if family in ("midpoint", "disagreement", "same_day") else "worst")
            preds.append(fitted.predict(queries))
        predictions = np.column_stack(preds)
    elif family == "seasonal":
        month = dates.astype("datetime64[M]").astype(int) % 12
        medians = np.array([np.median(y[month[:n] == m], axis=0) for m in range(12)])
        predictions = medians[month[n:]].reshape(len(queries), 6)
    else:
        preds = []
        for target in y.reshape(n, 6).T:
            estimator.fit(x, np.log(target))
            kwargs = {"output_type": "median"} if family == "tabicl" else {}
            preds.append(np.exp(estimator.predict(queries, **kwargs)))
        predictions = np.column_stack(preds)
    elapsed = perf_counter() - started
    if predictions.shape != (489, 6) or not np.isfinite(predictions).all():
        raise RuntimeError("Incomplete six-output predictions.")
    print(json.dumps(dict(family=family, train=n, queries=len(queries), features=x.shape[1],
                          outputs=6, seconds=round(elapsed, 3),
                          peak_working_set_MiB=round(proc.memory_info().peak_wset / 2**20, 1))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("family", choices=MODELS)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    run(parser.parse_args())
