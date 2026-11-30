"""Tune the main Pareto rivals (NSGA-II, MOEA/D) with an allowance comparable to SNM-MAS.

SNM-MAS was tuned over 132 configurations on seeds 2000-2009 in scenarios A and B. Here NSGA-II gets
30 configurations and MOEA/D 90 (120 in all) on the same tuning seeds, scenarios, bounds and budget,
with one shared configuration per method chosen by mean hypervolume over A and B.
Scenario C and all final seeds are untouched.
"""
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from choice_design.pareto import hypervolume_mc
from choice_design.snm_experiments import load_bounds, run_jobs

TUNE_SEEDS = range(2000, 2010)
POP = [16, 24, 40, 60, 80, 120]
MUT = [1, 2, 3, 4, 6]
NEIGH = [4, 8, 16]
GRIDS = {
    "NSGA2": [{"population_size": p, "max_mutations": m} for p, m in itertools.product(POP, MUT)],
    "MOEAD": [{"population_size": p, "max_mutations": m, "moead_neighborhood": k}
              for p, m, k in itertools.product(POP, MUT, NEIGH)],
}
SCEN = {"a": "default.yaml", "b": "scenario_b.yaml"}

if __name__ == "__main__":
    out = ROOT / "results_pilot"
    rows = []
    for method, grid in GRIDS.items():
        for tag, name in SCEN.items():
            bpath = out / f"bounds_{tag}.json"
            jobs = [{"scenario": str(ROOT / "config" / name), "method": method, "seed": s, "algorithm": c,
                     "bounds": str(bpath)} for c in grid for s in TUNE_SEEDS]
            res = run_jobs(jobs)
            load_bounds(bpath)
            for j, r in zip(jobs, res):
                rows.append({"method": method, "scenario": tag, **j["algorithm"], "seed": j["seed"],
                             "hv": hypervolume_mc(r["ext_archive"], samples=16000, seed=40000 + j["seed"])})
            print(method, tag, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "tuning_rivals.csv", index=False)
    chosen = {}
    for method, grid in GRIDS.items():
        keys = list(grid[0])
        g = df[df.method == method].groupby(["scenario"] + keys).hv.mean().reset_index()
        best = g.groupby(keys).hv.mean().sort_values(ascending=False)
        print(method, "\n", best.head(5))
        chosen[method] = {k: int(v) for k, v in zip(keys, best.index[0])}
    (out / "rivals_tuned.json").write_text(json.dumps(chosen, indent=2))
    print(chosen)
