"""Frozen validation block: SNM-MAS (unchanged) against default and tuned NSGA-II and MOEA/D.

Seeds 8000-8023 (new), scenarios A, B and C, bounds from the existing pilots (unchanged), budget 1,200.
Tuned settings come from scripts/tune_rivals.py (results_pilot/rivals_tuned.json).
Primary: hypervolume. Equivalence margin for SNM-MAS vs the tuned rival: 0.03 hypervolume (about 10% of
scenario A/C level), fixed before the run; paired TOST on per-seed differences.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from choice_design.experiments import holm_adjust
from choice_design.pareto import nondominated_indices
from choice_design.snm_experiments import load_bounds, quality_row, run_jobs

SEEDS = list(range(8000, 8024))
assert not set(SEEDS) & (set(range(1000, 1005)) | set(range(2000, 2010)) | set(range(3000, 3024)) | set(range(4000, 4024))
                         | set(range(5000, 5024)) | set(range(6000, 6005)) | set(range(7000, 7024)))
SCEN = {"a": "default.yaml", "b": "scenario_b.yaml", "c": "scenario_c.yaml"}
MARGIN = 0.03
RIVALS = ["MOEAD", "NSGA2", "MOEAD_Tuned", "NSGA2_Tuned"]


def tost(d, margin):
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    p_lo = 1 - stats.t.cdf((d.mean() + margin) / se, n - 1)   # H0: diff <= -margin
    p_hi = stats.t.cdf((d.mean() - margin) / se, n - 1)       # H0: diff >= +margin
    return float(max(p_lo, p_hi))


if __name__ == "__main__":
    tuned = json.loads((ROOT / "results_pilot" / "rivals_tuned.json").read_text())
    out = ROOT / "results_rivals_tuned"
    out.mkdir(exist_ok=True)
    for tag, name in SCEN.items():
        scen = str(ROOT / "config" / name)
        b = str(ROOT / "results_pilot" / f"bounds_{tag}.json")
        jobs = []
        for s in SEEDS:
            jobs.append({"scenario": scen, "method": "SNMMAS", "seed": s, "bounds": b})
            for m in ("MOEAD", "NSGA2"):
                jobs.append({"scenario": scen, "method": m, "seed": s, "bounds": b})
                jobs.append({"scenario": scen, "method": m, "label": m + "_Tuned", "seed": s, "bounds": b,
                             "algorithm": tuned[m]})
        res = run_jobs(jobs)
        load_bounds(b)  # the reporting box must be set in this process before scoring
        by = {(r["seed"], r["method"]): r for r in res}
        rows = []
        for s in SEEDS:
            pooled = np.vstack([by[(s, m)]["ext_archive"] for m in ["SNMMAS"] + RIVALS])
            ref = pooled[nondominated_indices(pooled)]
            for m in ["SNMMAS"] + RIVALS:
                r = by[(s, m)]
                rows.append({"seed": s, "method": m, "evaluations": r["evaluations"], **quality_row(r["ext_archive"], ref, s)})
        q = pd.DataFrame(rows)
        q.to_csv(out / f"quality_{tag}.csv", index=False)
        wide = q.pivot(index="seed", columns="method", values="hypervolume")
        comp = []
        for r in RIVALS:
            d = (wide["SNMMAS"] - wide[r]).to_numpy()
            boots = np.random.default_rng(7).choice(d, size=(5000, len(d)), replace=True).mean(axis=1)
            comp.append({"rival": r, "mean_diff": d.mean(), "ci_lo": np.quantile(boots, .025), "ci_hi": np.quantile(boots, .975),
                         "wilcoxon_p": float(wilcoxon(d).pvalue), "wins": int((d > 0).sum()), "tost_p": tost(d, MARGIN)})
        c = pd.DataFrame(comp)
        c["holm_p"] = holm_adjust(c["wilcoxon_p"].to_numpy())
        c.to_csv(out / f"comparisons_{tag}.csv", index=False)
        print(tag, "\n", q.groupby("method").hypervolume.agg(["mean", "std"]).round(4), "\n", c.round(4), flush=True)
    print(json.dumps(tuned))
