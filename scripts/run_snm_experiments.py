"""Final SNM-MAS study: both scenarios, 24 search seeds, all methods, estimation, paired tests."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from choice_design.experiments import holm_adjust
from choice_design.mnl import common_uniforms, estimate_mnl, simulate_counts_from_uniforms
from choice_design.pareto import nondominated_indices
from choice_design.snm_experiments import (
    EXT_KEYS, METHOD_ORDER, build_problem, load_bounds, load_scenario, quality_row, run_jobs,
)

FINAL_SEEDS = list(range(5000, 5024))  # earlier runs: 3000-3023 (v1), 4000-4023 (v2) kept in results_snm_v1_seeds3000 / results_snm_v2_seeds4000
assert not set(FINAL_SEEDS) & (set(range(1000, 1005)) | set(range(2000, 2010)) | set(range(3000, 3024)) | set(range(4000, 4024))), "seed sets must be disjoint"
SCEN = {"a": "default.yaml", "b": "scenario_b.yaml"}
RIVALS = ["RandomSearch", "PointCE", "BayesCE", "EWCE", "BayesSA", "NSGA2", "MOEAD", "PCMAS"]
SNM_VAR = ["SNM_NoPrice", "SNM_NoConflict", "SNM_Shuffled", "SNM_ProbesOnly", "SNM_BoxScaled"]
REPS, RESPONDENTS, BOOT = 5, 600, 5000


def paired_tests(df, metric, higher_better, rivals, ref="SNMMAS"):
    """SNM-MAS minus rival per seed; Wilcoxon p, bootstrap CI over seeds, Holm across rivals."""
    wide = df.pivot(index="seed", columns="method", values=metric)
    rng = np.random.default_rng(7)
    rows = []
    for r in rivals:
        d = (wide[ref] - wide[r]).to_numpy()
        d = d if higher_better else -d  # positive = SNM-MAS better
        boots = rng.choice(d, size=(BOOT, len(d)), replace=True).mean(axis=1)
        try:
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        except ValueError:
            p = 1.0
        rows.append({"metric": metric, "rival": r, "mean_advantage": d.mean(), "ci_lo": np.quantile(boots, 0.025),
                     "ci_hi": np.quantile(boots, 0.975), "wilcoxon_p": p, "wins": int((d > 0).sum()), "n": len(d)})
    out = pd.DataFrame(rows)
    out["holm_p"] = holm_adjust(out["wilcoxon_p"].to_numpy())
    return out


def run_scenario(tag, name, seeds, out, workers, budget=None):
    out.mkdir(parents=True, exist_ok=True)
    bpath = ROOT / "results_pilot" / f"bounds_{tag}.json"
    scen = str(ROOT / "config" / name)
    methods = METHOD_ORDER
    jobs = [{"scenario": scen, "method": m, "seed": s, "bounds": str(bpath), "budget": budget}
            for s in seeds for m in methods]
    res = run_jobs(jobs, workers)
    load_bounds(bpath)
    cfg = load_scenario(scen)
    problem = build_problem(cfg)
    by = {(r["seed"], r["method"]): r for r in res}

    qrows, drows, erows = [], [], []
    for s in seeds:
        pooled = np.vstack([by[(s, m)]["ext_archive"] for m in methods if len(by[(s, m)]["ext_archive"])])
        ref = pooled[nondominated_indices(pooled)]
        for m in methods:
            r = by[(s, m)]
            qrows.append({"seed": s, "method": m, **quality_row(r["ext_archive"], ref, s)})
            drows.append({"seed": s, "method": m, "evaluations": r["evaluations"], "wall_seconds": r["wall_seconds"],
                          **dict(zip(EXT_KEYS, r["selected_ext"])), **r["metadata"]})
            if m.startswith("SNM") and r["trace"]:
                pd.DataFrame(r["trace"]).to_csv(out / f"trace_{m}_{s}.csv", index=False)
            if s == seeds[0]:
                pd.DataFrame(r["ext_archive"], columns=EXT_KEYS).to_csv(out / f"archive_{m}_{s}.csv", index=False)
        for rep in range(REPS):
            u = common_uniforms(problem, RESPONDENTS, 500000 + s * 100 + rep)
            for m in methods:
                d = by[(s, m)]["selected_design"]
                est, conv, _ = estimate_mnl(problem, d, simulate_counts_from_uniforms(problem, d, problem.theta_true, u))
                err = est - problem.theta_true
                it = problem.attr_index[problem.vot_time_attr]
                ic = problem.attr_index[problem.vot_cost_attr]
                erows.append({"seed": s, "rep": rep, "method": m, "converged": conv,
                              "ase_scaled": float(np.mean(err**2)),
                              "vot_abs_log_error": problem.vot_abs_log_error(est, problem.theta_true)})
    q, d, e = pd.DataFrame(qrows), pd.DataFrame(drows), pd.DataFrame(erows)
    q.to_csv(out / "archive_quality.csv", index=False)
    d.to_csv(out / "design_runs.csv", index=False)
    e.to_csv(out / "estimation_runs.csv", index=False)
    eseed = e.groupby(["seed", "method"], as_index=False)[["ase_scaled", "vot_abs_log_error"]].mean()
    # Two Holm families per metric: eight external rivals, and the SNM-MAS ablation variants.
    comps = []
    for metric, hb, frame in [("hypervolume", True, q), ("igd_plus", False, q), ("additive_epsilon", False, q),
                              ("ase_scaled", False, eseed), ("vot_abs_log_error", False, eseed)]:
        for fam, group in [("rivals", RIVALS), ("variants", SNM_VAR)]:
            t = paired_tests(frame, metric, hb, group)
            t["family"] = fam
            comps.append(t)
    pd.concat(comps).to_csv(out / "comparisons.csv", index=False)
    summ = q.groupby("method").agg(hv=("hypervolume", "mean"), hv_sd=("hypervolume", "std"),
                                   igd=("igd_plus", "mean"), eps=("additive_epsilon", "mean"),
                                   arch=("archive_size", "mean"))
    summ = summ.join(eseed.groupby("method").agg(rmse=("ase_scaled", lambda x: float(np.sqrt(x.mean()))),
                                                 vot_err=("vot_abs_log_error", "mean")))
    summ = summ.join(d.groupby("method").agg(wall=("wall_seconds", "mean"), evals=("evaluations", "mean")))
    summ.sort_values("hv", ascending=False).to_csv(out / "summary.csv")
    print(tag, "\n", summ.sort_values("hv", ascending=False).round(4), flush=True)


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    seeds = FINAL_SEEDS[:2] if smoke else FINAL_SEEDS
    root = ROOT / ("results_snm_smoke" if smoke else "results_snm")
    for tag, name in SCEN.items():
        run_scenario(tag, name, seeds, root / tag, workers=22, budget=100 if smoke else None)
