"""Sensitivity-Message Negotiation multi-agent search (SNM-MAS).

Objective-specialist agents post cell-wise sensitivity messages (the full
objective-vector effect of candidate coordinate changes). A coordinator
classifies the messages into consensual and contested moves, ranks them with
adaptive objective prices, and composes several compatible moves into one
child, so the messages steer the search direction rather than only crediting
agents after the fact.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from .algorithms import ObjectiveCache, SearchResult
from .messaging import PriceBoard, Probe, classify, post_messages, score, select_agent_messages
from .pareto import (
    OBJECTIVE_LOWER,
    OBJECTIVE_UPPER,
    compromise_index,
    crowding_distance,
    environmental_selection,
    hypervolume_mc,
    nondominated_indices,
)
from .problem import ChoiceDesignProblem


def niche_selection(values: np.ndarray, weights: np.ndarray, lo: np.ndarray, hi: np.ndarray, max_size: int) -> np.ndarray:
    """Decomposition-style archive: best Tchebycheff member per reference direction.

    Members that are best for several directions are kept once; remaining slots
    are filled from the first non-dominated front by largest crowding distance.
    """
    z = (np.asarray(values, dtype=float) - lo) / np.maximum(hi - lo, 1e-12)
    g = np.max(weights[:, None, :] * z[None, :, :], axis=2)  # (directions, members)
    chosen = list(dict.fromkeys(int(i) for i in np.argmin(g, axis=1)))[:max_size]
    if len(chosen) < max_size:
        rest = [i for i in environmental_selection(values, len(values)) if int(i) not in chosen]
        chosen += [int(i) for i in rest[: max_size - len(chosen)]]
    return np.asarray(chosen, dtype=int)


class SNMMultiAgentSearch:
    def __init__(
        self,
        problem: ChoiceDesignProblem,
        cfg: dict,
        *,
        use_prices: bool = True,
        use_conflict: bool = True,
        shuffle_messages: bool = False,
        label: str = "SNMMAS",
        message_policy: str = "all",
    ):
        self.niching = str(cfg.get("snm", {}).get("archive", "crowding")) == "niching"
        self.problem = problem
        self.cfg = cfg
        self.snm = cfg.get("snm", {})
        self.use_prices = use_prices
        self.use_conflict = use_conflict
        self.shuffle_messages = shuffle_messages
        self.label = label
        if message_policy not in {"all", "objective", "uniform"}:
            raise ValueError("message_policy must be all, objective or uniform")
        self.message_policy = message_policy
        self.n_obj = len(problem.objective_names)

    def _parent(self, archive, values, prices, rng) -> np.ndarray:
        n = len(archive)
        tour = rng.choice(n, size=min(int(self.cfg.get("tournament_size", 2)), n), replace=False)
        a = int(rng.choice(self.n_obj, p=prices))
        if rng.random() < float(self.cfg.get("tournament_bias", 0.8)):
            return archive[int(tour[int(np.argmin(values[tour, a]))])]
        cd = crowding_distance(values)[tour]
        return archive[int(tour[int(np.argmax(np.where(np.isfinite(cd), cd, 1e12)))])]

    def _compose(self, parent, moves: list[Probe], k: int, rng, obj) -> np.ndarray | None:
        child, used = parent.copy(), set()
        for pr in moves:
            if pr.cell in used:
                continue
            child[pr.cell] = pr.child[pr.cell]
            used.add(pr.cell)
            if len(used) >= k:
                break
        if len(used) < 2 or obj.remaining <= 0:
            return None
        repaired, _ = self.problem.repair(
            child, rng, attempts=int(self.cfg.get("repair_attempts", 30)), mode="targeted", return_info=True
        )
        if repaired is None:
            return None
        try:
            obj(repaired)
        except RuntimeError:
            return None
        return repaired

    def run(self, seed: int, prior_draws: np.ndarray, prior_mean: np.ndarray) -> SearchResult:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        budget = int(self.cfg["evaluation_budget"])
        obj = ObjectiveCache(self.problem, prior_draws, prior_mean, budget)
        pop_n = min(int(self.cfg["population_size"]), budget)
        archive_size = int(self.cfg["archive_size"])
        repair_attempts = int(self.cfg.get("repair_attempts", 30))
        lo, hi = OBJECTIVE_LOWER, OBJECTIVE_UPPER
        s = self.snm

        designs = []
        while obj.remaining > 0 and len(designs) < pop_n:
            d = self.problem.random_design(rng)
            obj(d)
            designs.append(d)
        values = np.vstack([obj(d) for d in designs])
        weights = None
        if self.niching:
            w = rng.dirichlet(np.ones(self.n_obj), size=max(0, archive_size - self.n_obj))
            weights = np.vstack([np.eye(self.n_obj) * 0.999 + 0.001 / self.n_obj, w])
            weights = np.maximum(weights, 1e-3)
        # "archive" scaling uses the running ideal/nadir of the current candidate set, as MOEA/D
        # does, so the search never sees the fixed reporting box; "box" reproduces the earlier
        # box-aligned behaviour and is kept as an ablation.
        def scale(v: np.ndarray):
            if str(s.get("scaling", "archive")) == "box":
                return lo, hi
            mn = v.min(axis=0)
            return mn, np.maximum(v.max(axis=0), mn + 1e-6)

        select = (lambda v, n: niche_selection(v, weights, *scale(v), n)) if self.niching else environmental_selection
        keep = select(values, min(archive_size, len(designs)))
        archive = [designs[i] for i in keep]
        archive_values = values[keep]

        board = PriceBoard(self.n_obj, float(s.get("price_step", 0.2)), float(s.get("price_floor", 0.03)))
        board.update(archive_values, *scale(archive_values))
        flat = np.full(self.n_obj, 1.0 / self.n_obj)
        trace: list[dict[str, Any]] = []
        n_probes = n_composites = rounds = stalls = 0

        while obj.remaining > 0 and stalls < 50:
            rounds += 1
            prices = board.prices if self.use_prices else flat
            parent = self._parent(archive, archive_values, prices, rng)
            pv = obj(parent)
            before = obj.evaluations
            probes = post_messages(
                self.problem, parent, pv, obj, list(range(self.n_obj)), rng,
                int(s.get("cells_per_agent", 1)), int(s.get("levels_per_cell", 2)), repair_attempts,
            )
            n_probes += len(probes)
            children = [pr.child for pr in probes]

            # Decision signal: true deltas, or permuted deltas for the shuffled control.
            seen = probes if self.message_policy == "all" else select_agent_messages(
                probes, list(range(self.n_obj)), self.message_policy
            )
            if self.shuffle_messages and seen:
                perm = rng.permutation(len(seen))
                seen = [Probe(p.cell, p.level, p.child, seen[j].delta, p.agent_objective) for p, j in zip(seen, perm)]
            slo, shi = scale(archive_values)
            if self.use_conflict:
                consensual, contested = classify(seen, float(s.get("tolerance", 0.02)), slo, shi)
            else:
                consensual, contested = [], classify(seen, 1e9, slo, shi)[0]
            k = int(s.get("compose_k", 3))
            conc = float(s.get("price_concentration", 0.0))
            n_plans = int(s.get("composites_per_round", 2))
            plans = []
            for i in range(n_plans):
                # Plan 0 is consensual-only under the board prices; later plans negotiate
                # under price vectors sampled around the board prices so that composite
                # children aim at different regions of the front.
                p_i = prices if (i < 2 or conc <= 0) else rng.dirichlet(conc * prices + 1e-3)
                pool = consensual if i == 0 else consensual + contested
                plans.append(sorted(pool, key=lambda pr: -score(pr, p_i, slo, shi)))
            for moves in plans:
                c = self._compose(parent, moves, k, rng, obj)
                if c is not None:
                    children.append(c)
                    n_composites += 1

            if children:
                stalls = 0
                combined = archive + children
                cv = np.vstack([obj(d) for d in combined])
                keep = select(cv, min(archive_size, len(combined)))
                archive, archive_values = [combined[i] for i in keep], cv[keep]
                board.update(archive_values, *scale(archive_values))
            else:
                stalls += 1
                if obj.remaining > 0:
                    d = self.problem.random_design(rng)
                    obj(d)

            nd = nondominated_indices(archive_values)
            ndv = archive_values[nd]
            sel = ndv[compromise_index(ndv)]
            trace.append({
                "generation": rounds,
                "evaluations": obj.evaluations,
                "new_evaluations": obj.evaluations - before,
                "archive_size": len(archive),
                "nondominated": len(nd),
                "hypervolume": hypervolume_mc(ndv, samples=5000, seed=5000 + rounds),
                **{name: sel[i] for i, name in enumerate(self.problem.objective_names)},
                **{f"price_{n}": float(board.prices[i]) for i, n in enumerate(self.problem.objective_names)},
            })

        nd = nondominated_indices(archive_values)
        nd_designs = [archive[i] for i in nd]
        ndv = archive_values[nd]
        idx = compromise_index(ndv)
        return SearchResult(
            nd_designs[idx], ndv[idx], nd_designs, ndv, trace, obj.evaluations,
            metadata={
                "probes": n_probes,
                "composites": n_composites,
                "rounds": rounds,
                "wall_seconds": time.perf_counter() - t0,
                "final_prices": board.prices.tolist(),
                "use_prices": self.use_prices,
                "use_conflict": self.use_conflict,
                "shuffle_messages": self.shuffle_messages,
                "message_policy": self.message_policy,
            },
        )
