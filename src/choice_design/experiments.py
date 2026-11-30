from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from .algorithms import MOEADSearch, NSGA2Search, ParetoCoordinatedMultiAgentSearch, SearchResult
from .baselines import (
    bayesian_simulated_annealing_search,
    coordinate_exchange_search,
    random_budget_search,
    random_feasible_search,
)
from .mnl import common_uniforms, estimate_mnl, simulate_counts_from_uniforms
from .pareto import additive_epsilon, hypervolume_mc, igd_plus, nondominated_indices
from .problem import ChoiceDesignProblem
from .snm import SNMMultiAgentSearch


METHODS = [
    "RandomFeasible",
    "RandomSearch",
    "PointCE",
    "BayesCE",
    "EWCE",
    "BayesSA",
    "NSGA2",
    "MOEAD",
    "PCMAS",
    "SNMMAS",
]
SNM_VARIANTS = ["SNM_NoPrice", "SNM_NoConflict", "SNM_Shuffled", "SNM_ProbesOnly", "SNM_BoxScaled"]
BUDGET_MATCHED_METHODS = ["RandomSearch", "PointCE", "BayesCE", "EWCE", "BayesSA", "NSGA2", "MOEAD", "PCMAS", "SNMMAS"]
MOO_METHODS = ["RandomSearch", "NSGA2", "MOEAD", "PCMAS", "SNMMAS"]


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_problem(cfg: dict) -> ChoiceDesignProblem:
    return ChoiceDesignProblem(cfg["problem"], cfg["prior"], cfg.get("difficulty", {}))


def run_method(
    problem: ChoiceDesignProblem,
    cfg: dict,
    method: str,
    algorithm_seed: int,
    prior_draws: np.ndarray,
    prior_mean: np.ndarray,
) -> SearchResult:
    acfg = cfg["algorithm"]
    if method == "RandomFeasible":
        return random_feasible_search(problem, acfg, algorithm_seed, prior_draws, prior_mean)
    if method == "RandomSearch":
        return random_budget_search(problem, acfg, algorithm_seed, prior_draws, prior_mean)
    if method == "PointCE":
        return coordinate_exchange_search(problem, acfg, algorithm_seed, prior_draws, prior_mean, target="point")
    if method == "BayesCE":
        return coordinate_exchange_search(problem, acfg, algorithm_seed, prior_draws, prior_mean, target="bayes")
    if method == "EWCE":
        return coordinate_exchange_search(problem, acfg, algorithm_seed, prior_draws, prior_mean, target="ew")
    if method == "VOTCE":
        return coordinate_exchange_search(problem, acfg, algorithm_seed, prior_draws, prior_mean, target="vot")
    if method == "BayesSA":
        return bayesian_simulated_annealing_search(problem, acfg, algorithm_seed, prior_draws, prior_mean)
    if method == "NSGA2":
        return NSGA2Search(problem, acfg).run(algorithm_seed, prior_draws, prior_mean)
    if method == "MOEAD":
        return MOEADSearch(problem, acfg).run(algorithm_seed, prior_draws, prior_mean)
    if method == "PCMAS":
        return ParetoCoordinatedMultiAgentSearch(problem, acfg).run(algorithm_seed, prior_draws, prior_mean)
    snm_cfg = {**acfg, "snm": cfg.get("snm", {})}
    snm_flags = {
        "SNMMAS": {},
        "SNM_NoPrice": {"use_prices": False},
        "SNM_NoConflict": {"use_conflict": False},
        "SNM_Shuffled": {"shuffle_messages": True},
        "SNM_ProbesOnly": {},
        "SNM_BoxScaled": {},
    }
    if method == "SNM_ProbesOnly":
        snm_cfg["snm"] = {**snm_cfg["snm"], "composites_per_round": 0}
    if method == "SNM_BoxScaled":
        snm_cfg["snm"] = {**snm_cfg["snm"], "scaling": "box"}
    if method in snm_flags:
        return SNMMultiAgentSearch(problem, snm_cfg, label=method, **snm_flags[method]).run(
            algorithm_seed, prior_draws, prior_mean
        )
    raise KeyError(method)


def paired_bootstrap_diff(
    df: pd.DataFrame,
    metric: str,
    method_a: str,
    method_b: str,
    resamples: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Cluster paired bootstrap over independent search seeds.

    Each sampled seed retains all paired response replications. This preserves
    both the nested design and common-random-number pairing across methods.
    """
    wide = df.pivot_table(index=["search_seed", "response_rep"], columns="method", values=metric).dropna()
    diff = (wide[method_a] - wide[method_b]).rename("difference").reset_index()
    by_seed = [g["difference"].to_numpy() for _, g in diff.groupby("search_seed", sort=True)]
    if not by_seed or len({len(values) for values in by_seed}) != 1:
        raise ValueError("paired bootstrap requires complete, equally sized response clusters")
    clustered = np.vstack(by_seed)
    rng = np.random.default_rng(seed)
    sampled_seeds = rng.integers(0, len(clustered), size=(resamples, len(clustered)))
    means = clustered[sampled_seeds].mean(axis=(1, 2))
    return float(clustered.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def trace_auc(trace: list[dict], budget: int) -> float:
    if not trace or "hypervolume" not in trace[0]:
        return float("nan")
    x = np.array([0] + [int(r["evaluations"]) for r in trace], dtype=float)
    y = np.array([0.0] + [float(r.get("hypervolume", 0.0)) for r in trace], dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    x = np.clip(x, 0, budget)
    if x[-1] < budget:
        x = np.append(x, budget)
        y = np.append(y, y[-1])
    return float(np.trapezoid(y, x) / budget)


def _external_archive(
    problem: ChoiceDesignProblem,
    result: SearchResult,
    test_draws: np.ndarray,
    prior_mean: np.ndarray,
) -> np.ndarray:
    rows = []
    for d in result.archive_designs:
        metrics = problem.external_metrics(d, test_draws, prior_mean)
        rows.append([
            metrics["test_bayes_d"],
            metrics["test_tail_d"],
            metrics["difficulty"],
            metrics["level_imbalance"],
            metrics["correlation"],
        ])
    arr = np.asarray(rows, dtype=float)
    return arr[nondominated_indices(arr)] if len(arr) else arr


def main_benchmark(cfg: dict, out_dir: str | Path):
    out = Path(out_dir)
    for sub in ["tables", "designs", "traces", "archives"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    problem = build_problem(cfg)
    ecfg = cfg["experiment"]
    search_seeds = int(ecfg["search_seeds"])
    search_seed_start = int(ecfg.get("search_seed_start", 0))
    response_reps = int(ecfg["response_replications_per_search"])
    respondents = int(ecfg["respondents"])
    budget = int(cfg["algorithm"]["evaluation_budget"])

    design_rows: list[dict] = []
    estimation_rows: list[dict] = []
    archive_rows: list[dict] = []
    selected: dict[tuple[int, str], np.ndarray] = {}

    for s in range(search_seed_start, search_seed_start + search_seeds):
        print(f"[main] seed {s-search_seed_start+1}/{search_seeds} (global seed {s})", flush=True)
        prior_draws = problem.sample_prior_draws(10000 + s, n=problem.train_draw_count)
        test_draws = problem.sample_prior_draws(20000 + s, n=problem.test_draw_count)
        prior_mean = problem.theta_prior_mean
        seed_results: dict[str, tuple[SearchResult, np.ndarray]] = {}

        for m_idx, method in enumerate(METHODS):
            print(f"  {method}", flush=True)
            started = time.perf_counter()
            result = run_method(
                problem,
                cfg,
                method,
                algorithm_seed=30000 + s * 1009 + m_idx * 100003,
                prior_draws=prior_draws,
                prior_mean=prior_mean,
            )
            elapsed = time.perf_counter() - started
            d = result.selected_design
            selected[(s, method)] = d
            dom, plaus, dup = problem.hard_violation_counts(d)
            ext = problem.external_metrics(d, test_draws, prior_mean)
            ext_archive = _external_archive(problem, result, test_draws, prior_mean)
            seed_results[method] = (result, ext_archive)
            design_rows.append({
                "search_seed": s,
                "method": method,
                "point_d_error": problem.d_error(d, prior_mean),
                "train_bayes_d": result.selected_objectives[0],
                "train_tail_d": result.selected_objectives[1],
                "train_difficulty": result.selected_objectives[2],
                "train_level_imbalance": result.selected_objectives[3],
                "train_correlation": result.selected_objectives[4],
                **ext,
                "dominance_violations": dom,
                "plausibility_violations": plaus,
                "duplicate_tasks": dup,
                "evaluations": result.evaluations,
                "budget_matched": method in BUDGET_MATCHED_METHODS,
                "wall_seconds": elapsed,
                "archive_size": len(ext_archive),
                "train_hv_auc": trace_auc(result.trace, budget),
                **{k: v for k, v in result.metadata.items() if isinstance(v, (int, float, bool, str))},
            })
            if result.trace:
                pd.DataFrame(result.trace).to_csv(out / "traces" / f"{method}_seed{s}.csv", index=False)
            np.save(out / "designs" / f"{method}_seed{s}.npy", d)
            if s == 0:
                pd.DataFrame(problem.design_rows(d)).to_csv(out / "designs" / f"{method}_selected.csv", index=False)
                pd.DataFrame(
                    ext_archive,
                    columns=["test_bayes_d", "test_tail_d", "difficulty", "level_imbalance", "correlation"],
                ).to_csv(out / "archives" / f"{method}_external_archive_seed0.csv", index=False)

        # A pooled out-of-sample reference front makes IGD+ and epsilon comparable
        # among methods under the same seed and prior test sample.
        pooled = np.vstack([seed_results[m][1] for m in MOO_METHODS if len(seed_results[m][1])])
        reference = pooled[nondominated_indices(pooled)]
        for method in METHODS:
            result, ext_archive = seed_results[method]
            hv = hypervolume_mc(ext_archive, samples=16000, seed=40000 + s)
            igd = igd_plus(ext_archive, reference)
            eps = additive_epsilon(ext_archive, reference)
            archive_rows.append({
                "search_seed": s,
                "method": method,
                "test_hypervolume": hv,
                "test_igd_plus": igd,
                "test_additive_epsilon": eps,
                "archive_size": len(ext_archive),
            })

        # Common random numbers pair all methods within search seed and replication.
        for r in range(response_reps):
            uniforms = common_uniforms(problem, respondents, 500000 + s * 100 + r)
            for method in METHODS:
                d = selected[(s, method)]
                counts = simulate_counts_from_uniforms(problem, d, problem.theta_true, uniforms)
                est, conv, iters = estimate_mnl(problem, d, counts)
                err = est - problem.theta_true
                raw_est = problem.raw_slopes(est)
                raw_true = problem.raw_slopes(problem.theta_true)
                raw_err = raw_est - raw_true
                row = {
                    "search_seed": s,
                    "response_rep": r,
                    "method": method,
                    "converged": conv,
                    "iterations": iters,
                    "ase_scaled": float(np.mean(err**2)),
                    "vot_abs_log_error": problem.vot_abs_log_error(est, problem.theta_true),
                }
                slope_names = [a.lower().replace(" ", "_") for a in problem.attributes]
                for k, name in enumerate(slope_names):
                    row[f"beta_{name}"] = raw_est[k]
                    row[f"err_{name}"] = raw_err[k]
                    row[f"sqerr_{name}"] = raw_err[k] ** 2
                for j in range(1, problem.J):
                    name = problem.alternatives[j].lower().replace(" ", "_")
                    row[f"asc_{name}"] = est[problem.K + j - 1]
                    row[f"err_asc_{name}"] = err[problem.K + j - 1]
                    row[f"sqerr_asc_{name}"] = err[problem.K + j - 1] ** 2
                estimation_rows.append(row)

    design_df = pd.DataFrame(design_rows)
    estimation_df = pd.DataFrame(estimation_rows)
    archive_df = pd.DataFrame(archive_rows)
    design_df.to_csv(out / "tables" / "main_design_runs.csv", index=False)
    estimation_df.to_csv(out / "tables" / "main_estimation_runs.csv", index=False)
    archive_df.to_csv(out / "tables" / "main_archive_quality_runs.csv", index=False)

    numeric_design = [
        "point_d_error", "test_bayes_d", "test_tail_d", "test_q90_d", "difficulty",
        "level_imbalance", "correlation", "max_abs_correlation", "correlation_condition_number",
        "correlation_min_eigenvalue", "correlation_constant_columns", "evaluations", "wall_seconds",
        "archive_size", "train_hv_auc",
    ]
    dsum = design_df.groupby("method", sort=False)[numeric_design].agg(["mean", "std"]).reset_index()
    dsum.columns = ["method" if c[0] == "method" else f"{c[0]}_{c[1]}" for c in dsum.columns]
    dsum.to_csv(out / "tables" / "main_design_summary.csv", index=False)
    asum = archive_df.groupby("method", sort=False).agg(
        test_hypervolume_mean=("test_hypervolume", "mean"),
        test_hypervolume_std=("test_hypervolume", "std"),
        test_igd_plus_mean=("test_igd_plus", "mean"),
        test_igd_plus_std=("test_igd_plus", "std"),
        test_additive_epsilon_mean=("test_additive_epsilon", "mean"),
        test_additive_epsilon_std=("test_additive_epsilon", "std"),
        archive_size_mean=("archive_size", "mean"),
    ).reset_index()
    asum.to_csv(out / "tables" / "main_archive_quality_summary.csv", index=False)

    est_summary = []
    slope_names = [a.lower().replace(" ", "_") for a in problem.attributes]
    asc_names = [a.lower().replace(" ", "_") for a in problem.alternatives[1:]]
    for method, g in estimation_df.groupby("method", sort=False):
        row = {
            "method": method,
            "convergence_rate": g["converged"].mean(),
            "mean_iterations": g["iterations"].mean(),
            "rmse_all_scaled": float(np.sqrt(g["ase_scaled"].mean())),
            "vot_abs_log_error_mean": float(g["vot_abs_log_error"].mean()),
        }
        for name in slope_names:
            row[f"bias_{name}"] = g[f"err_{name}"].mean()
            row[f"rmse_{name}"] = np.sqrt(g[f"sqerr_{name}"].mean())
        for name in asc_names:
            row[f"bias_asc_{name}"] = g[f"err_asc_{name}"].mean()
            row[f"rmse_asc_{name}"] = np.sqrt(g[f"sqerr_asc_{name}"].mean())
        est_summary.append(row)
    esum = pd.DataFrame(est_summary)
    esum.to_csv(out / "tables" / "main_estimation_summary.csv", index=False)

    diffs = []
    for other in [m for m in METHODS if m != "PCMAS"]:
        mean, lo, hi = paired_bootstrap_diff(
            estimation_df,
            "ase_scaled",
            "PCMAS",
            other,
            int(ecfg["bootstrap_resamples"]),
            99,
        )
        diffs.append({
            "comparison": f"PCMAS - {other}",
            "mean_paired_ASE_difference": mean,
            "ci_2.5": lo,
            "ci_97.5": hi,
        })
    pd.DataFrame(diffs).to_csv(out / "tables" / "paired_bootstrap_differences.csv", index=False)
    return design_df, estimation_df, archive_df, dsum, esum, asum


def ablation_study(cfg: dict, out_dir: str | Path) -> pd.DataFrame:
    out = Path(out_dir)
    problem = build_problem(cfg)
    variants = {
        "Full_PCMAS": dict(adaptive_allocation=True, include_explorer=True, repair_mode="targeted", use_specialists=True),
        "Equal_Budgets": dict(adaptive_allocation=False, include_explorer=True, repair_mode="targeted", use_specialists=True),
        "No_Explorer": dict(adaptive_allocation=True, include_explorer=False, repair_mode="targeted", use_specialists=True),
        "Reject_Only": dict(adaptive_allocation=True, include_explorer=True, repair_mode="reject", use_specialists=True),
        "Generic_Pareto_Search": dict(adaptive_allocation=False, include_explorer=True, repair_mode="targeted", use_specialists=False),
    }
    rows = []
    seed_start = int(cfg["experiment"].get("ablation_seed_start", 0))
    for s in range(seed_start, seed_start + int(cfg["experiment"]["ablation_seeds"])):
        print(f"[ablation] seed {s-seed_start+1} (global seed {s})", flush=True)
        train = problem.sample_prior_draws(61000 + s, n=problem.train_draw_count)
        test = problem.sample_prior_draws(62000 + s, n=problem.test_draw_count)
        archives: dict[str, np.ndarray] = {}
        raw: dict[str, tuple[SearchResult, float]] = {}
        for i, (name, options) in enumerate(variants.items()):
            started = time.perf_counter()
            result = ParetoCoordinatedMultiAgentSearch(problem, cfg["algorithm"], label=name, **options).run(
                63000 + s * 1009 + i * 100003, train, problem.theta_prior_mean
            )
            elapsed = time.perf_counter() - started
            ext = _external_archive(problem, result, test, problem.theta_prior_mean)
            archives[name] = ext
            raw[name] = (result, elapsed)
        pooled = np.vstack(list(archives.values()))
        reference = pooled[nondominated_indices(pooled)]
        for name in variants:
            result, elapsed = raw[name]
            ext = archives[name]
            selected_metrics = problem.external_metrics(result.selected_design, test, problem.theta_prior_mean)
            rows.append({
                "seed": s,
                "variant": name,
                **selected_metrics,
                "hypervolume": hypervolume_mc(ext, samples=16000, seed=64000 + s),
                "igd_plus": igd_plus(ext, reference),
                "epsilon": additive_epsilon(ext, reference),
                "archive_size": len(ext),
                "evaluations": result.evaluations,
                "wall_seconds": elapsed,
                "hv_auc": trace_auc(result.trace, int(cfg["algorithm"]["evaluation_budget"])),
                **{k: v for k, v in result.metadata.items() if isinstance(v, (int, float, bool, str))},
            })
    df = pd.DataFrame(rows)
    df.to_csv(out / "tables" / "ablation_runs.csv", index=False)
    df.groupby("variant", sort=False).mean(numeric_only=True).reset_index().to_csv(
        out / "tables" / "ablation_summary.csv", index=False
    )
    return df


def prior_draw_sensitivity(cfg: dict, out_dir: str | Path) -> pd.DataFrame:
    out = Path(out_dir)
    problem = build_problem(cfg)
    rows = []
    for n in cfg["experiment"]["prior_draw_sensitivity_sizes"]:
        print(f"[prior draws] M={n}", flush=True)
        for s in range(int(cfg["experiment"]["sensitivity_seeds"])):
            train = problem.sample_prior_draws(71000 + 1000 * int(n) + s, n=int(n))
            test = problem.sample_prior_draws(72000 + s, n=problem.test_draw_count)
            started = time.perf_counter()
            result = ParetoCoordinatedMultiAgentSearch(problem, cfg["algorithm"]).run(
                73000 + 1000 * int(n) + s, train, problem.theta_prior_mean
            )
            elapsed = time.perf_counter() - started
            ext = problem.external_metrics(result.selected_design, test, problem.theta_prior_mean)
            archive = _external_archive(problem, result, test, problem.theta_prior_mean)
            rows.append({
                "train_draws": int(n),
                "seed": s,
                **ext,
                "hypervolume": hypervolume_mc(archive, samples=16000, seed=74000 + s),
                "archive_size": len(archive),
                "wall_seconds": elapsed,
            })
    df = pd.DataFrame(rows)
    df.to_csv(out / "tables" / "prior_draw_sensitivity_runs.csv", index=False)
    summary = df.groupby("train_draws", sort=False).agg(
        seed_count=("seed", "count"),
        test_bayes_d_mean=("test_bayes_d", "mean"),
        test_bayes_d_std=("test_bayes_d", "std"),
        test_tail_d_mean=("test_tail_d", "mean"),
        test_tail_d_std=("test_tail_d", "std"),
        test_q90_d_mean=("test_q90_d", "mean"),
        test_q90_d_std=("test_q90_d", "std"),
        difficulty_mean=("difficulty", "mean"),
        difficulty_std=("difficulty", "std"),
        level_imbalance_mean=("level_imbalance", "mean"),
        level_imbalance_std=("level_imbalance", "std"),
        correlation_mean=("correlation", "mean"),
        correlation_std=("correlation", "std"),
        hypervolume_mean=("hypervolume", "mean"),
        hypervolume_std=("hypervolume", "std"),
        archive_size_mean=("archive_size", "mean"),
        archive_size_std=("archive_size", "std"),
        wall_seconds_mean=("wall_seconds", "mean"),
        wall_seconds_std=("wall_seconds", "std"),
    ).reset_index()
    summary.to_csv(out / "tables" / "prior_draw_sensitivity_summary.csv", index=False)
    return df


def difficulty_sensitivity(cfg: dict, out_dir: str | Path) -> pd.DataFrame:
    out = Path(out_dir)
    base = build_problem(cfg)
    rows = []
    variants = cfg["experiment"]["difficulty_variants"]
    for name, vals in variants.items():
        print(f"[difficulty] {name}", flush=True)
        problem = base.clone_with_difficulty(vals)
        for s in range(int(cfg["experiment"]["sensitivity_seeds"])):
            train = problem.sample_prior_draws(81000 + s, n=problem.train_draw_count)
            test = problem.sample_prior_draws(82000 + s, n=problem.test_draw_count)
            result = ParetoCoordinatedMultiAgentSearch(problem, cfg["algorithm"]).run(
                83000 + s + 10000 * list(variants).index(name), train, problem.theta_prior_mean
            )
            ext = problem.external_metrics(result.selected_design, test, problem.theta_prior_mean)
            archive = _external_archive(problem, result, test, problem.theta_prior_mean)
            rows.append({
                "variant": name,
                "seed": s,
                "entropy_lower": vals[0],
                "entropy_upper": vals[1],
                "pmax_lower": vals[2],
                "pmax_upper": vals[3],
                "gap_upper": vals[4],
                **ext,
                "hypervolume": hypervolume_mc(archive, samples=16000, seed=84000 + s),
            })
    df = pd.DataFrame(rows)
    df.to_csv(out / "tables" / "difficulty_sensitivity_runs.csv", index=False)
    df.groupby("variant", sort=False).mean(numeric_only=True).reset_index().to_csv(
        out / "tables" / "difficulty_sensitivity_summary.csv", index=False
    )
    return df


def prior_distribution_stress(cfg: dict, out_dir: str | Path) -> pd.DataFrame:
    out = Path(out_dir)
    problem = build_problem(cfg)
    rows = []
    for s in range(int(cfg["experiment"]["search_seeds"])):
        for method in METHODS:
            design = np.load(out / "designs" / f"{method}_seed{s}.npy")
            for dist in ["normal", "diffuse", "correlated", "mixture", "shifted"]:
                test = problem.sample_prior_draws(91000 + s, n=problem.test_draw_count, distribution=dist)
                metrics = problem.external_metrics(design, test, problem.theta_prior_mean)
                rows.append({"search_seed": s, "method": method, "test_distribution": dist, **metrics})
    df = pd.DataFrame(rows)
    df.to_csv(out / "tables" / "prior_distribution_stress_runs.csv", index=False)
    df.groupby(["test_distribution", "method"], sort=False).mean(numeric_only=True).reset_index().to_csv(
        out / "tables" / "prior_distribution_stress_summary.csv", index=False
    )
    return df


def scaling_study(
    cfg_small: dict,
    cfg_medium: dict,
    out_dir: str | Path,
) -> pd.DataFrame:
    out = Path(out_dir)
    rows = []
    for scenario, cfg in [("small", cfg_small), ("medium", cfg_medium)]:
        print(f"[scaling] {scenario}", flush=True)
        problem = build_problem(cfg)
        methods = ["RandomSearch", "NSGA2", "MOEAD", "PCMAS"]
        seeds = int(cfg_small["experiment"]["scaling_seeds"])
        for s in range(seeds):
            train = problem.sample_prior_draws(101000 + s, n=problem.train_draw_count)
            test = problem.sample_prior_draws(102000 + s, n=problem.test_draw_count)
            seed_archives = {}
            seed_results = {}
            for i, method in enumerate(methods):
                started = time.perf_counter()
                result = run_method(problem, cfg, method, 103000 + s * 1009 + i * 100003, train, problem.theta_prior_mean)
                elapsed = time.perf_counter() - started
                ext = _external_archive(problem, result, test, problem.theta_prior_mean)
                seed_archives[method] = ext
                seed_results[method] = (result, elapsed)
            pooled = np.vstack(list(seed_archives.values()))
            # For scaling only, IGD+ is calculated in the scenario-specific pooled
            # objective space; values are not compared across scenarios.
            ref = pooled[nondominated_indices(pooled)]
            for method in methods:
                result, elapsed = seed_results[method]
                ext = seed_archives[method]
                selected_metrics = problem.external_metrics(result.selected_design, test, problem.theta_prior_mean)
                rows.append({
                    "scenario": scenario,
                    "tasks": problem.T,
                    "alternatives": problem.J,
                    "attributes": problem.K,
                    "decision_cells": problem.T * problem.J * problem.K,
                    "parameters": problem.P,
                    "seed": s,
                    "method": method,
                    **selected_metrics,
                    "igd_plus": igd_plus(ext, ref),
                    "archive_size": len(ext),
                    "evaluations": result.evaluations,
                    "wall_seconds": elapsed,
                })
    df = pd.DataFrame(rows)
    df.to_csv(out / "tables" / "scaling_runs.csv", index=False)
    df.groupby(["scenario", "method"], sort=False).mean(numeric_only=True).reset_index().to_csv(
        out / "tables" / "scaling_summary.csv", index=False
    )
    return df


def heterogeneity_stress(cfg: dict, out_dir: str | Path) -> pd.DataFrame:
    out = Path(out_dir)
    problem = build_problem(cfg)
    rows = []
    # Two known segments create a transparent latent-class stress test.
    theta_a = problem.theta_true.copy()
    theta_b = problem.theta_true.copy()
    theta_a[: problem.K] *= np.array([1.25, 0.80, 1.15][: problem.K])
    theta_b[: problem.K] *= np.array([0.75, 1.25, 0.85][: problem.K])
    theta_a[problem.K :] += 0.15
    theta_b[problem.K :] -= 0.15
    respondents = int(cfg["experiment"]["respondents"]) // 2
    methods = METHODS
    available_main = int(cfg["experiment"]["search_seeds"])
    for s in range(int(cfg["experiment"]["heterogeneity_seeds"])):
        designs = {method: np.load(out / "designs" / f"{method}_seed{s % available_main}.npy") for method in methods}
        for r in range(int(cfg["experiment"]["heterogeneity_response_replications"])):
            ua = common_uniforms(problem, respondents, 113000 + s * 100 + r)
            ub = common_uniforms(problem, respondents, 114000 + s * 100 + r)
            for method, d in designs.items():
                ca = simulate_counts_from_uniforms(problem, d, theta_a, ua)
                cb = simulate_counts_from_uniforms(problem, d, theta_b, ub)
                ea, conva, _ = estimate_mnl(problem, d, ca)
                eb, convb, _ = estimate_mnl(problem, d, cb)
                rmse = np.sqrt((np.mean((ea - theta_a) ** 2) + np.mean((eb - theta_b) ** 2)) / 2.0)
                rows.append({
                    "seed": s,
                    "response_rep": r,
                    "method": method,
                    "segment_a_converged": conva,
                    "segment_b_converged": convb,
                    "known_class_parameter_rmse_scaled": rmse,
                })
    df = pd.DataFrame(rows)
    df.to_csv(out / "tables" / "heterogeneity_runs.csv", index=False)
    df.groupby("method", sort=False).mean(numeric_only=True).reset_index().to_csv(
        out / "tables" / "heterogeneity_summary.csv", index=False
    )
    return df


def write_summary_json(cfg: dict, out_dir: str | Path):
    out = Path(out_dir)
    payload = {"configuration": cfg, "tables": {}}
    for path in sorted((out / "tables").glob("*_summary.csv")):
        payload["tables"][path.stem] = pd.read_csv(path).to_dict(orient="records")
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def holm_adjust(pvals) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values, returned in the input order."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
