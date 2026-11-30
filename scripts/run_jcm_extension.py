"""Frozen, separate JCM extension experiments. Historical result directories are untouched.

Methods: objective-guided versus identical message selection, five- vs six-
objective tuned MOEA/D, and a VOT-focused CE reference.
Search seeds 9000+ are disjoint from conference, earlier JCM and tuning runs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from choice_design.experiments import holm_adjust
from choice_design.mnl import common_uniforms, estimate_mnl, simulate_counts_from_uniforms
from choice_design.pareto import hypervolume_mc, nondominated_indices
from choice_design.snm_experiments import build_problem, load_bounds, load_scenario, run_jobs

SCENARIOS = {"a": "default.yaml", "b": "scenario_b.yaml", "c": "scenario_c.yaml"}
METHODS = ("SNM_Specialist", "SNM_Identical", "MOEAD_5", "MOEAD_6", "VOTCE")

def jobs_for(scen, bounds, seeds, budget, tuned):
    jobs = []
    for s in seeds:
        common = {"scenario": str(scen), "bounds": str(bounds), "seed": s, "budget": budget}
        jobs += [
            {**common, "method": "SNMMAS", "label": "SNM_Specialist", "snm_policy": "objective"},
            {**common, "method": "SNMMAS", "label": "SNM_Identical", "snm_policy": "uniform"},
            {**common, "method": "MOEAD", "label": "MOEAD_5", "objective_count": 5, "algorithm": tuned},
            {**common, "method": "MOEAD", "label": "MOEAD_6", "algorithm": tuned},
            {**common, "method": "VOTCE", "label": "VOTCE"},
        ]
    return jobs

def analyze(tag, out, runs, seeds, n_reps):
    load_bounds(ROOT / "results_pilot" / f"bounds_{tag}.json")
    cfg = load_scenario(ROOT / "config" / SCENARIOS[tag])
    problem = build_problem(cfg)
    quality = []
    estimates = []
    for s in seeds:
        subset = [r for r in runs if r["seed"] == s]
        assert len(subset) == len(METHODS)
        pooled = np.vstack([r["ext_archive"] for r in subset])
        ref = pooled[nondominated_indices(pooled)]
        for r in subset:
            assert r["evaluations"] == cfg["algorithm"].get("evaluation_budget", 1200) or r["evaluations"] > 0
            # A shared, method-independent reference box and random points per seed.
            hv = hypervolume_mc(r["ext_archive"], samples=100000, seed=40000+s)
            quality.append({"scenario": tag, "seed": s, "method": r["method"],
                            "evaluations": r["evaluations"], "hypervolume": hv,
                            "nondominated": len(r["ext_archive"]),
                            **dict(zip(["bayes_d", "tail_d", "difficulty",
                                       "imbalance", "correlation", "vot_rse"], r["selected_ext"])),
                            **r["metadata"]})
            np.savez_compressed(out / f"{tag}_{s}_{r['method']}.npz",
                                design=r["selected_design"], archive=r["ext_archive"],
                                selected_ext=r["selected_ext"])
        if n_reps:
            for rep in range(n_reps):
                uniforms = common_uniforms(problem, int(cfg["experiment"]["respondents"]), 900000+s*17+rep)
                for r in subset:
                    counts = simulate_counts_from_uniforms(problem, r["selected_design"],
                                                          problem.theta_true, uniforms)
                    theta, conv, iters = estimate_mnl(problem, r["selected_design"], counts)
                    estimates.append({"scenario": tag, "seed": s, "method": r["method"],
                                      "rep": rep, "converged": bool(conv),
                                      "iterations": int(iters),
                                      "scaled_rmse": float(np.sqrt(np.mean((theta-problem.theta_true)**2))),
                                      "signed_vot_log_error": problem.vot_signed_abs_log_error(theta, problem.theta_true),
                                      "legacy_vot_log_error": problem.vot_abs_log_error(theta, problem.theta_true),
                                      "vot_sign_reversed": int(problem.vot_sign_reversed(theta, problem.theta_true)),
                                      "vot_cost_per_hour": problem.vot_in_cost_per_hour(theta)})
    q = pd.DataFrame(quality)
    q.to_csv(out / f"quality_{tag}.csv", index=False)
    if estimates:
        pd.DataFrame(estimates).to_csv(out / f"estimation_{tag}.csv", index=False)
    return q

def comparisons(q):
    rows = []
    wide = q.pivot(index="seed", columns="method", values="hypervolume")
    for a,b in (("SNM_Specialist", "SNM_Identical"),
                ("SNM_Specialist", "MOEAD_6"),
                ("MOEAD_6", "MOEAD_5")):
        differences = (wide[a]-wide[b]).to_numpy()
        rng = np.random.default_rng(71)
        boot = rng.choice(differences, size=(3000,len(differences)), replace=True).mean(axis=1)
        rows.append({"comparison": a+" - "+b, "mean_hv_delta": differences.mean(),
                     "ci_low": np.quantile(boot, .025), "ci_high": np.quantile(boot, .975),
                     "wins": int((differences>0).sum()),
                     "p_wilcoxon": float(wilcoxon(differences).pvalue) if len(differences)>1 else np.nan})
    d = pd.DataFrame(rows)
    if d.p_wilcoxon.notna().all():
        d["p_holm"] = holm_adjust(d.p_wilcoxon.to_numpy())
    return d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    ap.add_argument("--seed-count", type=int, default=24)
    ap.add_argument("--seed-start", type=int, default=9000)
    ap.add_argument("--budget", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--response-reps", type=int, default=5)
    ap.add_argument("--output", default="results_jcm_revision")
    a = ap.parse_args()
    if a.seed_start < 9000:
        raise ValueError("New revision seed blocks must start at 9000 or above")
    out = ROOT / a.output
    out.mkdir(exist_ok=True)
    import json
    tuned = json.loads((ROOT / "results_pilot" / "rivals_tuned.json").read_text())["MOEAD"]
    from choice_design.snm_experiments import run_jobs
    seeds = list(range(a.seed_start, a.seed_start+a.seed_count))
    for tag in a.tags:
        scen=ROOT / "config" / SCENARIOS[tag]
        bounds=ROOT / "results_pilot" / f"bounds_{tag}.json"
        jobs=jobs_for(scen,bounds,seeds,a.budget,tuned)
        print(f"Scenario {tag}: {len(jobs)} fully charged runs, {a.budget} evaluations each", flush=True)
        runs = run_jobs(jobs, workers=a.workers)
        for r in runs:
            if r["evaluations"] != a.budget:
                raise AssertionError(f"Unmatched budget for {tag}/{r['method']}/{r['seed']}: {r['evaluations']}")
        q=analyze(tag,out,runs,seeds,a.response_reps)
        c=comparisons(q)
        c.to_csv(out/f"comparisons_{tag}.csv",index=False)
        print(q.groupby("method").agg(hv=("hypervolume","mean"),vot=("vot_rse","mean"),
                                     d=("bayes_d","mean")),flush=True)
        print(c.to_string(index=False),flush=True)
    (out/"PROTOCOL.txt").write_text(
        f"Frozen new protocol; seeds={seeds}; budget={a.budget}; samples=100000; "
        f"reps={a.response_reps}; MOEAD tuned config={tuned}; historical results untouched.\n")
    print("Completed independent extension protocol.",flush=True)

if __name__=="__main__":
    main()
