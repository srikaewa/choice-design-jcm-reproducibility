"""Parallel job runner and reference-front utilities for the SNM-MAS study."""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from .experiments import run_method
from .pareto import (
    OBJECTIVE_LOWER,
    OBJECTIVE_UPPER,
    additive_epsilon,
    hypervolume_mc,
    igd_plus,
    nondominated_indices,
    set_objective_bounds,
)
from .problem import ChoiceDesignProblem
from .objective_views import FiveObjectiveChoiceView
from .snm import SNMMultiAgentSearch

# Fixed order: the algorithm seed of a method never depends on which methods run.
METHOD_ORDER = [
    "RandomFeasible", "RandomSearch", "PointCE", "BayesCE", "EWCE", "BayesSA", "NSGA2",
    "MOEAD", "PCMAS", "SNMMAS", "SNM_NoPrice", "SNM_NoConflict", "SNM_Shuffled",
    "SNM_ProbesOnly", "SNM_BoxScaled", "VOTCE",
]
EXT_KEYS = ["test_bayes_d", "test_tail_d", "difficulty", "level_imbalance", "correlation", "test_vot_se"]


def load_scenario(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def build_problem(cfg: dict) -> ChoiceDesignProblem:
    return ChoiceDesignProblem(cfg["problem"], cfg["prior"], cfg.get("difficulty", {}))


def save_bounds(path: str | Path, lower, upper) -> None:
    Path(path).write_text(json.dumps({"lower": list(map(float, lower)), "upper": list(map(float, upper))}))


def load_bounds(path: str | Path) -> None:
    b = json.loads(Path(path).read_text())
    set_objective_bounds(b["lower"], b["upper"])


def external_archive(problem, result, test_draws, prior_mean) -> np.ndarray:
    rows = []
    for d in result.archive_designs:
        m = problem.external_metrics(d, test_draws, prior_mean)
        rows.append([m[k] for k in EXT_KEYS])
    arr = np.asarray(rows, dtype=float)
    return arr[nondominated_indices(arr)] if len(arr) else arr


def run_job(job: dict) -> dict:
    """job: scenario (path), method, seed, optional snm (overrides), budget, bounds (path)."""
    cfg = load_scenario(job["scenario"])
    if job.get("bounds"):
        load_bounds(job["bounds"])
    if job.get("snm"):
        cfg["snm"] = {**cfg.get("snm", {}), **job["snm"]}
    if job.get("algorithm"):
        cfg["algorithm"] = {**cfg["algorithm"], **job["algorithm"]}
    if job.get("budget"):
        cfg["algorithm"]["evaluation_budget"] = int(job["budget"])
    problem = build_problem(cfg)
    s = int(job["seed"])
    prior_draws = problem.sample_prior_draws(10000 + s, n=problem.train_draw_count)
    test_draws = problem.sample_prior_draws(20000 + s, n=problem.test_draw_count)
    m_idx = METHOD_ORDER.index(job["method"])
    search_problem = FiveObjectiveChoiceView(problem) if job.get("objective_count") == 5 else problem
    if job.get("objective_count") not in (None, 5):
        raise ValueError("objective_count can only select the five-objective comparison view")
    seed = 30000 + s * 1009 + m_idx * 100003
    t0 = time.perf_counter()
    if job.get("snm_policy"):
        if job["method"] != "SNMMAS":
            raise ValueError("snm_policy requires SNMMAS")
        acfg = {**cfg["algorithm"], "snm": cfg.get("snm", {})}
        res = SNMMultiAgentSearch(search_problem, acfg, message_policy=job["snm_policy"]).run(
            seed, prior_draws, problem.theta_prior_mean)
    else:
        res = run_method(search_problem, cfg, job["method"], seed, prior_draws, problem.theta_prior_mean)
    wall = time.perf_counter() - t0
    ext_arch = external_archive(problem, res, test_draws, problem.theta_prior_mean)
    sel = problem.external_metrics(res.selected_design, test_draws, problem.theta_prior_mean)
    return {
        "method": job.get("label", job["method"]), "seed": s, "scenario": job["scenario"], "evaluations": res.evaluations,
        "wall_seconds": wall, "ext_archive": ext_arch, "selected_design": res.selected_design,
        "selected_ext": np.array([sel[k] for k in EXT_KEYS]),
        "metadata": {**{k: v for k, v in res.metadata.items() if isinstance(v, (int, float, bool, str))},
                     "search_objective_count": len(search_problem.objective_names)},
        "trace": res.trace,
    }


def run_jobs(jobs: list[dict], workers: int = 22) -> list[dict]:
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(run_job, jobs, chunksize=1))


def pilot_bounds(results: list[dict], margin: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    """Bounds from the pooled non-dominated front of the multi-objective methods."""
    pooled = np.vstack([r["ext_archive"] for r in results if len(r["ext_archive"])])
    front = pooled[nondominated_indices(pooled)]
    lo, hi = front.min(axis=0), front.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    return np.maximum(lo - margin * span, 0.0), hi + margin * span


def quality_row(archive: np.ndarray, reference: np.ndarray, seed: int) -> dict:
    return {
        "hypervolume": hypervolume_mc(archive, samples=16000, seed=40000 + seed),
        "igd_plus": igd_plus(archive, reference),
        "additive_epsilon": additive_epsilon(archive, reference),
        "archive_size": len(archive),
    }
