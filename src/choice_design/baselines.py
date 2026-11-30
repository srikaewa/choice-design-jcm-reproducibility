from __future__ import annotations

import math
import numpy as np

from .algorithms import ObjectiveCache, SearchResult
from .pareto import compromise_index, environmental_selection, hypervolume_mc, nondominated_indices
from .problem import ChoiceDesignProblem


def random_feasible_search(
    problem: ChoiceDesignProblem,
    cfg: dict,
    seed: int,
    prior_draws: np.ndarray,
    prior_mean: np.ndarray,
) -> SearchResult:
    rng = np.random.default_rng(seed)
    d = problem.random_design(rng)
    v = problem.objectives(d, prior_draws, prior_mean).as_array()
    return SearchResult(d, v, [d], np.asarray([v]), [], 1)


def random_budget_search(
    problem: ChoiceDesignProblem,
    cfg: dict,
    seed: int,
    prior_draws: np.ndarray,
    prior_mean: np.ndarray,
) -> SearchResult:
    rng = np.random.default_rng(seed)
    budget = int(cfg["evaluation_budget"])
    obj = ObjectiveCache(problem, prior_draws, prior_mean, budget)
    archive: list[np.ndarray] = []
    values = np.empty((0, len(problem.objective_names)), dtype=float)
    trace = []
    batch_designs: list[np.ndarray] = []
    batch_values: list[np.ndarray] = []
    while obj.remaining > 0:
        d = problem.random_design(rng)
        try:
            v = obj(d)
        except RuntimeError:
            break
        batch_designs.append(d)
        batch_values.append(v)
        if len(batch_designs) >= 40 or obj.remaining == 0:
            combined_designs = archive + batch_designs
            combined_values = np.vstack([values, np.vstack(batch_values)]) if len(values) else np.vstack(batch_values)
            keep = environmental_selection(combined_values, min(int(cfg["archive_size"]), len(combined_designs)))
            archive = [combined_designs[i] for i in keep]
            values = combined_values[keep]
            batch_designs, batch_values = [], []
            nd = nondominated_indices(values)
            trace.append({
                "evaluations": obj.evaluations,
                "archive_size": len(archive),
                "nondominated": len(nd),
                "hypervolume": hypervolume_mc(values[nd], samples=5000, seed=8000 + obj.evaluations),
            })
    nd = nondominated_indices(values)
    nd_designs = [archive[i] for i in nd]
    nd_values = values[nd]
    idx = compromise_index(nd_values)
    return SearchResult(nd_designs[idx], nd_values[idx], nd_designs, nd_values, trace, obj.evaluations)


def coordinate_exchange_search(
    problem: ChoiceDesignProblem,
    cfg: dict,
    seed: int,
    prior_draws: np.ndarray,
    prior_mean: np.ndarray,
    target: str = "point",
    repair_mode: str = "targeted",
) -> SearchResult:
    if target not in {"point", "bayes", "ew", "vot"}:
        raise ValueError("target must be point, bayes, ew, or vot")
    rng = np.random.default_rng(seed)
    budget = int(cfg["evaluation_budget"])
    d = problem.random_design(rng)
    scalar_cache: dict[bytes, float] = {}
    evaluations = 0
    trace = []

    def scalar(c: np.ndarray) -> float:
        nonlocal evaluations
        key = np.asarray(c, dtype=np.int16).tobytes()
        if key not in scalar_cache:
            if evaluations >= budget:
                raise RuntimeError("budget exhausted")
            if target == "point":
                value = problem.d_error(c, prior_mean)
            elif target == "bayes":
                value = problem.geometric_mean(problem.d_errors(c, prior_draws))
            elif target == "vot":
                value = problem.geometric_mean(problem.vot_relative_ses(c, prior_draws))
            else:
                value = problem.ew_d_error(c, prior_draws)
            scalar_cache[key] = float(value)
            evaluations += 1
        return scalar_cache[key]

    current = scalar(d)
    iteration = 0
    no_improve = 0
    while evaluations < budget and no_improve < 300:
        iteration += 1
        t = int(rng.integers(0, problem.T))
        j = int(rng.integers(0, problem.J))
        k = int(rng.integers(0, problem.K))
        candidates: list[np.ndarray] = [d]
        scores: list[float] = [current]
        for level in rng.permutation(problem.n_levels[j, k]):
            if evaluations >= budget:
                break
            if int(level) == int(d[t, j, k]):
                continue
            c = d.copy()
            c[t, j, k] = int(level)
            c = problem.repair(
                c,
                rng,
                attempts=int(cfg.get("repair_attempts", 30)),
                mode=repair_mode,
            )
            if c is None:
                continue
            try:
                score = scalar(c)
            except RuntimeError:
                break
            candidates.append(c)
            scores.append(score)
        best = int(np.argmin(scores))
        if scores[best] + 1e-14 < current:
            d, current = candidates[best], scores[best]
            no_improve = 0
        else:
            no_improve += 1
        if evaluations % 100 < problem.n_levels[j, k] or evaluations >= budget:
            trace.append({"iteration": iteration, "evaluations": evaluations, "criterion": current})

    # Continue random coordinate proposals if early stagnation stopped the main loop,
    # so the declared evaluation budget is actually used.
    fill_attempts = 0
    last_progress = evaluations
    while evaluations < budget and fill_attempts < budget * 20:
        fill_attempts += 1
        if fill_attempts % 100 == 0 and evaluations == last_progress:
            c = problem.random_design(rng)
        else:
            c = problem.mutate_random(d, rng, n_changes=int(rng.integers(1, 4)))
            c = problem.repair(c, rng, attempts=int(cfg.get("repair_attempts", 30)), mode=repair_mode)
            if c is None:
                continue
        before = evaluations
        try:
            s = scalar(c)
        except RuntimeError:
            break
        if evaluations > before:
            last_progress = evaluations
        if s < current:
            d, current = c, s
    # If the local neighborhood is exhausted, independent feasible candidates
    # complete the declared budget without changing the acceptance rule.
    while evaluations < budget:
        c = problem.random_design(rng)
        try:
            s = scalar(c)
        except RuntimeError:
            break
        if s < current:
            d, current = c, s

    v = problem.objectives(d, prior_draws, prior_mean).as_array()
    return SearchResult(d, v, [d], np.asarray([v]), trace, evaluations, metadata={"criterion": target})


def bayesian_simulated_annealing_search(
    problem: ChoiceDesignProblem,
    cfg: dict,
    seed: int,
    prior_draws: np.ndarray,
    prior_mean: np.ndarray,
    repair_mode: str = "targeted",
) -> SearchResult:
    rng = np.random.default_rng(seed)
    budget = int(cfg["evaluation_budget"])
    obj = ObjectiveCache(problem, prior_draws, prior_mean, budget)
    current_d = problem.random_design(rng)
    current_v = obj(current_d)
    current = float(current_v[0])
    best_d = current_d.copy()
    best_v = current_v.copy()
    t0 = float(cfg.get("sa_start_temperature", 0.08))
    t1 = float(cfg.get("sa_end_temperature", 0.001))
    trace = []
    accepted = 0
    while obj.remaining > 0:
        frac = obj.evaluations / max(1, budget - 1)
        temp = t0 * (t1 / t0) ** frac
        candidate = problem.mutate_random(
            current_d,
            rng,
            n_changes=int(rng.integers(1, int(cfg.get("max_mutations", 3)) + 1)),
        )
        candidate = problem.repair(
            candidate,
            rng,
            attempts=int(cfg.get("repair_attempts", 30)),
            mode=repair_mode,
        )
        if candidate is None:
            continue
        try:
            value = obj(candidate)
        except RuntimeError:
            break
        score = float(value[0])
        relative_delta = (score - current) / max(abs(current), 1e-12)
        if relative_delta <= 0 or rng.random() < math.exp(-relative_delta / max(temp, 1e-12)):
            current_d, current_v, current = candidate, value, score
            accepted += 1
        if score < float(best_v[0]):
            best_d, best_v = candidate.copy(), value.copy()
        if obj.evaluations % 100 == 0 or obj.remaining == 0:
            trace.append({
                "evaluations": obj.evaluations,
                "temperature": temp,
                "current_bayes_d": current,
                "best_bayes_d": float(best_v[0]),
                "acceptance_rate": accepted / max(1, obj.evaluations - 1),
            })
    return SearchResult(best_d, best_v, [best_d], np.asarray([best_v]), trace, obj.evaluations)
