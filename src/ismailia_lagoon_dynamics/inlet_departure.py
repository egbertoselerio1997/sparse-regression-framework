"""Transported and current inlet loads on the same eligible sampling dates."""

import csv
from datetime import datetime
from pathlib import Path
import numpy as np
from .benchmark_device import read_daily
from .tuned_comparison import RAW


def arrival_departure(site, dates, design):
    if site == "holdout":
        _, daily, _, _, inlet, _ = read_daily(RAW)
        rows = np.searchsorted(daily, dates)
        np.testing.assert_array_equal(daily[rows], dates)
        current = inlet[rows]
    else:
        with Path("data/external/water-treatment.data").open(newline="") as stream:
            raw = {
                np.datetime64(datetime.strptime(r[0][2:], "%d/%m/%y").date()): [
                    float(r[k]) if r[k] != "?" else np.nan for k in (4, 6)
                ]
                for r in csv.reader(stream)
                if r
            }
        current = np.array([raw[day] for day in dates])
    return np.concatenate([design, np.log(current)[:, None, :] - design[:, :, :2]], axis=2)
