"""Sensitivity messages and adaptive prices for negotiated multi-agent search."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .problem import ChoiceDesignProblem


@dataclass
class Probe:
    """One message: a candidate coordinate change and its effect on every objective."""

    cell: tuple[int, int, int]
    level: int
    child: np.ndarray
    delta: np.ndarray  # child objectives minus parent objectives, shape (n_objectives,)
    agent_objective: int = -1  # posting agent's target objective; -1 for legacy probes


def post_messages(
    problem: ChoiceDesignProblem,
    parent: np.ndarray,
    parent_values: np.ndarray,
    objective_fn: Callable[[np.ndarray], np.ndarray],
    agent_objectives: list[int],
    rng: np.random.Generator,
    cells_per_agent: int,
    levels_per_cell: int,
    repair_attempts: int,
) -> list[Probe]:
    """Each specialist samples cells and posts the full objective effect of each change.

    Every probe is evaluated through ``objective_fn`` so its cost is charged to
    the shared evaluation budget. The effect on all objectives, not only the
    posting agent's own, is visible to every agent.
    """
    probes: list[Probe] = []
    for agent_objective in agent_objectives:
        for _ in range(cells_per_agent):
            t = int(rng.integers(0, problem.T))
            j = int(rng.integers(0, problem.J))
            k = int(rng.integers(0, problem.K))
            current = int(parent[t, j, k])
            available = [v for v in range(problem.n_levels[j, k]) if v != current]
            if not available:
                continue
            for level in rng.choice(available, size=min(levels_per_cell, len(available)), replace=False):
                if getattr(objective_fn, "remaining", 1) <= 0:
                    return probes
                c = parent.copy()
                c[t, j, k] = int(level)
                repaired, _ = problem.repair(c, rng, attempts=repair_attempts, mode="targeted", return_info=True)
                if repaired is None or np.array_equal(repaired, parent):
                    continue
                try:
                    v = objective_fn(repaired)
                except RuntimeError:
                    return probes
                probes.append(Probe((t, j, k), int(level), repaired, v - parent_values, agent_objective))
    return probes


def _norm(delta: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return delta / np.maximum(upper - lower, 1e-12)


def classify(probes: list[Probe], tolerance: float, lower=None, upper=None) -> tuple[list[Probe], list[Probe]]:
    """Split probes into (consensual, contested); all-worse or no-gain probes are dropped.

    ``tolerance`` is in normalized objective units (change divided by the
    objective range) when ``lower``/``upper`` are given, otherwise absolute.
    """
    consensual: list[Probe] = []
    contested: list[Probe] = []
    for pr in probes:
        d = pr.delta if lower is None else _norm(pr.delta, lower, upper)
        improves = bool(np.any(d < -1e-12))
        if not improves:
            continue
        (consensual if np.all(d <= tolerance) else contested).append(pr)
    return consensual, contested


def score(probe: Probe, prices: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Price-weighted normalized improvement; higher is better."""
    return float(-np.sum(prices * _norm(probe.delta, lower, upper)))


class PriceBoard:
    """Adaptive objective prices: objectives lagging the archive front get more weight."""

    def __init__(self, n_objectives: int, step: float, floor: float):
        self.n = int(n_objectives)
        self.step = float(step)
        self.floor = float(floor)
        self.prices = np.full(self.n, 1.0 / self.n)

    def update(self, archive_values: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> None:
        v = (np.asarray(archive_values, dtype=float) - lower) / np.maximum(upper - lower, 1e-12)
        lag = np.median(v, axis=0) - np.min(v, axis=0)
        lag = np.maximum(lag, 0.0)
        target = lag / lag.sum() if lag.sum() > 1e-12 else np.full(self.n, 1.0 / self.n)
        free = self.prices - self.floor
        free = (1 - self.step) * free / free.sum() + self.step * target if free.sum() > 1e-12 else target
        self.prices = self.floor + (1.0 - self.n * self.floor) * free / free.sum()


def select_agent_messages(probes: list[Probe], agent_objectives: list[int], policy: str) -> list[Probe]:
    """Publish one charged probe per agent; no hidden objective evaluations.

    The same probes are evaluated and offered to the archive for both policies.
    Only which message the coordinator receives changes.
    """
    if policy not in {"objective", "uniform"}:
        raise ValueError(f"Unknown message policy: {policy}")
    selected = []
    for agent in agent_objectives:
        proposals = [p for p in probes if p.agent_objective == agent]
        if proposals:
            selected.append(min(proposals, key=lambda p: float(p.delta[agent])) if policy == "objective" else proposals[0])
    return selected
