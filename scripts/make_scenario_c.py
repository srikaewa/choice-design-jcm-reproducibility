"""Build config/scenario_c.yaml from the public Swissmetro stated-preference data.

Usage: python scripts/make_scenario_c.py path/to/swissmetro.dat
Source: https://transp-or.epfl.ch/data/swissmetro.dat (Bierlaire, Axhausen and Abay, 2001).
The data supply attribute ranges and an MNL fit (generic time, cost and headway slopes, ASCs for
train and Swissmetro against car). Designs remain simulated; only priors and ranges are empirical.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
PILOT_N = 300  # prior SD = SE of a pilot of this many choices
ALTS = ["Car", "Train", "Swissmetro"]


def load(path):
    d = pd.read_csv(path, sep="\t")
    d = d[d.PURPOSE.isin([1, 3]) & (d.CHOICE != 0) & (d.CAR_AV == 1) & (d.SM_AV == 1) & (d.TRAIN_AV == 1)]
    # four non-GA rows carry GA-style season-ticket cost codes (>500 CHF)
    return d[~((d.GA == 0) & ((d.TRAIN_CO > 500) | (d.SM_CO > 500)))]


def fit(d):
    ga = (d.GA == 0).values
    tt = np.c_[d.CAR_TT, d.TRAIN_TT, d.SM_TT] / 100.0
    co = np.c_[d.CAR_CO, d.TRAIN_CO * ga, d.SM_CO * ga] / 100.0
    he = np.c_[np.zeros(len(d)), d.TRAIN_HE, d.SM_HE] / 100.0
    y = np.array([{3: 0, 1: 1, 2: 2}[c] for c in d.CHOICE])

    def nll(b):
        v = b[0] * tt + b[1] * co + b[2] * he
        v[:, 1] += b[3]
        v[:, 2] += b[4]
        v = v - v.max(1, keepdims=True)
        p = np.exp(v)
        p /= p.sum(1, keepdims=True)
        return -np.log(p[np.arange(len(y)), y]).sum()

    r = minimize(nll, np.zeros(5), method="BFGS", options={"gtol": 1e-6})
    h = 1e-4
    H = np.zeros((5, 5))
    for i in range(5):
        for j in range(5):
            ei, ej = np.eye(5)[i] * h, np.eye(5)[j] * h
            H[i, j] = (nll(r.x + ei + ej) - nll(r.x + ei - ej) - nll(r.x - ei + ej) + nll(r.x - ei - ej)) / (4 * h * h)
    return r.x, np.sqrt(np.diag(np.linalg.inv(H))), len(y)


def levels(d, col, n=5, lo=10, hi=90):
    x = d[col][d.GA == 0] if col.endswith("_CO") and not col.startswith("CAR") else d[col]
    q = np.percentile(x, np.linspace(lo, hi, n))
    step = 5 if col.endswith("_TT") else 5
    return sorted({int(max(step, round(v / step) * step)) for v in q})


if __name__ == "__main__":
    d = load(sys.argv[1])
    b, se, n = fit(d)
    print("n", n, "beta (per 100 units)", b.round(3), "se", se.round(3), "VOT CHF/h", round(60 * b[0] / b[1], 1))
    lv = {
        "Car": {"Time": levels(d, "CAR_TT"), "Cost": levels(d, "CAR_CO"), "Headway": [0]},
        "Train": {"Time": levels(d, "TRAIN_TT"), "Cost": levels(d, "TRAIN_CO"), "Headway": [30, 60, 120]},
        "Swissmetro": {"Time": levels(d, "SM_TT"), "Cost": levels(d, "SM_CO"), "Headway": [10, 20, 30]},
    }
    print(lv)
    base = yaml.safe_load((ROOT / "config" / "default.yaml").read_text())
    base["problem"].update(
        name="swissmetro", tasks=12, alternatives=ALTS, attributes=["Time", "Cost", "Headway"], levels=lv,
        scales=[100.0, 100.0, 100.0], dominance_tolerance=[5.0, 5.0, 10.0],
    )
    base["problem"].pop("bus_faster_than_car_limit", None)
    base["problem"].pop("rail_reliability_worse_than_bus_limit", None)
    sd = (se * np.sqrt(n / PILOT_N)).round(3).tolist()
    base["prior"].update(
        true_raw_slopes=(b[:3] / 100.0).round(6).tolist(), true_asc=b[3:].round(3).tolist(),
        mean_scale=0.8, sd_scaled=sd[:3] + sd[3:],
    )
    (ROOT / "config" / "scenario_c.yaml").write_text(yaml.safe_dump(base, sort_keys=False))
    print("wrote config/scenario_c.yaml")
