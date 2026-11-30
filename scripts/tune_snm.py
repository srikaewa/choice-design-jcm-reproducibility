"""Tune SNM-MAS constants on tuning seeds 2000-2004 (disjoint from pilot and final seeds)."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from choice_design.pareto import hypervolume_mc, set_objective_bounds
from choice_design.snm_experiments import load_bounds, run_jobs

TUNE_SEEDS = range(2000, 2005)
GRID = {
    "tolerance": [0.0, 0.02, 0.05],
    "price_step": [0.1, 0.3],
    "cells_per_agent": [1, 2],
    "levels_per_cell": [1, 2],
    "compose_k": [2, 3, 4],
}
SCEN = {"a": "default.yaml", "b": "scenario_b.yaml"}

if __name__ == "__main__":
    out = ROOT / "results_pilot"
    keys = list(GRID)
    configs = [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]
    rows = []
    for tag, name in SCEN.items():
        bpath = out / f"bounds_{tag}.json"
        jobs = [
            {"scenario": str(ROOT / "config" / name), "method": "SNMMAS", "seed": s, "snm": c, "bounds": str(bpath)}
            for c in configs for s in TUNE_SEEDS
        ]
        res = run_jobs(jobs)
        load_bounds(bpath)
        for j, r in zip(jobs, res):
            rows.append({"scenario": tag, **j["snm"], "seed": j["seed"],
                         "hv": hypervolume_mc(r["ext_archive"], samples=16000, seed=40000 + j["seed"])})
    df = pd.DataFrame(rows)
    df.to_csv(out / "tuning_runs.csv", index=False)
    g = df.groupby(["scenario"] + keys).hv.mean().reset_index()
    best = g.groupby(keys).hv.mean().sort_values(ascending=False)
    print(best.head(8))
    chosen = dict(zip(keys, best.index[0]))
    chosen = {k: (int(v) if k in ("cells_per_agent", "levels_per_cell", "compose_k") else float(v)) for k, v in chosen.items()}
    (out / "snm_tuned.json").write_text(json.dumps(chosen, indent=2))
    print(chosen)
