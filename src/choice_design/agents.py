from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .problem import ChoiceDesignProblem, RepairInfo


@dataclass
class AgentOutcome:
    design: np.ndarray | None
    candidates: list[np.ndarray]
    evaluations: int
    repair_info: RepairInfo


class SearchAgent:
    name = "base"
    objective_index: int | None = None

    def propose(
        self,
        problem: ChoiceDesignProblem,
        parent: np.ndarray,
        objective_fn: Callable[[np.ndarray], np.ndarray],
        rng: np.random.Generator,
        max_mutations: int,
        repair_mode: str,
        repair_attempts: int,
    ) -> AgentOutcome:
        raise NotImplementedError


class TargetedCoordinateAgent(SearchAgent):
    def __init__(self, name: str, objective_index: int):
        self.name = name
        self.objective_index = objective_index

    def propose(self, problem, parent, objective_fn, rng, max_mutations, repair_mode, repair_attempts):
        t = int(rng.integers(0, problem.T))
        j = int(rng.integers(0, problem.J))
        k = int(rng.integers(0, problem.K))
        current = int(parent[t, j, k])
        available = [v for v in range(problem.n_levels[j, k]) if v != current]
        if not available:
            return AgentOutcome(None, [], 0, RepairInfo(success=False))
        # At most three coordinate alternatives are compared. The objective cache
        # enforces the global evaluation budget and may stop this loop early.
        candidates: list[np.ndarray] = []
        scores: list[float] = []
        total_info = RepairInfo()
        start_evals = getattr(objective_fn, "evaluations", 0)
        for level in rng.choice(available, size=min(3, len(available)), replace=False):
            if getattr(objective_fn, "remaining", 1) <= 0:
                break
            c = parent.copy()
            c[t, j, k] = int(level)
            repaired, info = problem.repair(
                c, rng, attempts=repair_attempts, mode=repair_mode, return_info=True
            )
            for field in ("clipped", "duplicates", "plausibility", "dominance", "attempts"):
                setattr(total_info, field, getattr(total_info, field) + getattr(info, field))
            total_info.success = total_info.success or info.success
            if repaired is None:
                continue
            try:
                value = objective_fn(repaired)
            except RuntimeError:
                break
            candidates.append(repaired)
            scores.append(float(value[self.objective_index]))
        evals = getattr(objective_fn, "evaluations", 0) - start_evals
        if not candidates:
            return AgentOutcome(None, [], evals, total_info)
        return AgentOutcome(candidates[int(np.argmin(scores))], candidates, evals, total_info)


class ExplorerAgent(SearchAgent):
    name = "explorer"
    objective_index = None

    def propose(self, problem, parent, objective_fn, rng, max_mutations, repair_mode, repair_attempts):
        n = int(rng.integers(1, max_mutations + 1))
        c = problem.mutate_random(parent, rng, n_changes=n)
        repaired, info = problem.repair(
            c, rng, attempts=repair_attempts, mode=repair_mode, return_info=True
        )
        start = getattr(objective_fn, "evaluations", 0)
        if repaired is not None and getattr(objective_fn, "remaining", 1) > 0:
            try:
                objective_fn(repaired)
            except RuntimeError:
                repaired = None
        return AgentOutcome(repaired, [] if repaired is None else [repaired], getattr(objective_fn, "evaluations", 0) - start, info)
