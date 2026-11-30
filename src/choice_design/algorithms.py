from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .agents import ExplorerAgent, TargetedCoordinateAgent
from .pareto import (
    compromise_index,
    crowding_distance,
    environmental_selection,
    hypervolume_mc,
    nondominated_indices,
)
from .problem import ChoiceDesignProblem, RepairInfo


@dataclass
class SearchResult:
    selected_design: np.ndarray
    selected_objectives: np.ndarray
    archive_designs: list[np.ndarray]
    archive_objectives: np.ndarray
    trace: list[dict[str, Any]]
    evaluations: int
    metadata: dict[str, Any] = field(default_factory=dict)


class ObjectiveCache:
    """Caches complete objective-vector evaluations and enforces a hard budget."""

    def __init__(
        self,
        problem: ChoiceDesignProblem,
        prior_draws: np.ndarray,
        prior_mean: np.ndarray,
        max_evaluations: int,
    ):
        self.problem = problem
        self.prior_draws = prior_draws
        self.prior_mean = prior_mean
        self.max_evaluations = int(max_evaluations)
        self.cache: dict[bytes, np.ndarray] = {}
        self.evaluations = 0

    @property
    def remaining(self) -> int:
        return max(0, self.max_evaluations - self.evaluations)

    @staticmethod
    def key(design: np.ndarray) -> bytes:
        return np.asarray(design, dtype=np.int16).tobytes()

    def __call__(self, design: np.ndarray) -> np.ndarray:
        key = self.key(design)
        if key not in self.cache:
            if self.evaluations >= self.max_evaluations:
                raise RuntimeError("Objective evaluation budget exhausted")
            self.cache[key] = self.problem.objectives(
                design, self.prior_draws, self.prior_mean
            ).as_array()
            self.evaluations += 1
        return self.cache[key]


class ParetoCoordinatedMultiAgentSearch:
    """Pareto search with objective-specialist agents and optional UCB allocation.

    Parent tournament rule for specialist a:
      1. sample tournament_size archive members uniformly without replacement;
      2. with probability rho choose the lowest normalized value on objective a;
      3. otherwise choose the member with the largest crowding distance.

    UCB reward is one archive-survival credit when a previously unseen child is
    retained after environmental selection. Equal allocation, explorer removal,
    reject-only feasibility handling, and generic-search controls are exposed for
    ablation experiments.
    """

    def __init__(
        self,
        problem: ChoiceDesignProblem,
        cfg: dict,
        *,
        adaptive_allocation: bool = True,
        include_explorer: bool = True,
        repair_mode: str = "targeted",
        use_specialists: bool = True,
        label: str = "PCMAS",
    ):
        self.problem = problem
        self.cfg = cfg
        self.adaptive_allocation = bool(adaptive_allocation)
        self.include_explorer = bool(include_explorer)
        self.repair_mode = repair_mode
        self.use_specialists = bool(use_specialists)
        self.label = label
        agents = []
        if use_specialists:
            agents.extend(
                TargetedCoordinateAgent(name, i)
                for i, name in enumerate(
                    ["efficiency", "robustness", "difficulty", "level_balance", "correlation"]
                )
            )
        if include_explorer or not agents:
            agents.append(ExplorerAgent())
        self.agents = agents

    def _choose_parent(
        self,
        archive: list[np.ndarray],
        values: np.ndarray,
        agent_index: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        n = len(archive)
        size = min(int(self.cfg.get("tournament_size", 2)), n)
        tournament = rng.choice(n, size=size, replace=False)
        agent = self.agents[agent_index]
        cd = crowding_distance(values)
        rho = float(self.cfg.get("tournament_bias", 0.8))
        if agent.objective_index is not None and rng.random() < rho:
            vals = values[tournament, agent.objective_index]
            chosen = int(tournament[int(np.argmin(vals))])
        else:
            local_cd = cd[tournament]
            finite = np.isfinite(local_cd)
            if finite.any():
                chosen = int(tournament[int(np.argmax(np.where(finite, local_cd, 1e12)))])
            else:
                chosen = int(rng.choice(tournament))
        return archive[chosen]

    def run(
        self,
        seed: int,
        prior_draws: np.ndarray,
        prior_mean: np.ndarray,
    ) -> SearchResult:
        rng = np.random.default_rng(seed)
        budget = int(self.cfg["evaluation_budget"])
        obj = ObjectiveCache(self.problem, prior_draws, prior_mean, budget)
        pop_n = min(int(self.cfg["population_size"]), budget)
        archive_size = int(self.cfg["archive_size"])
        repair_attempts = int(self.cfg.get("repair_attempts", 30))
        max_mut = int(self.cfg.get("max_mutations", 3))

        designs: list[np.ndarray] = []
        while obj.remaining > 0 and len(designs) < pop_n:
            d = self.problem.random_design(rng)
            try:
                obj(d)
            except RuntimeError:
                break
            designs.append(d)
        values = np.vstack([obj(d) for d in designs])
        keep = environmental_selection(values, min(archive_size, len(designs)))
        archive = [designs[i] for i in keep]
        archive_values = values[keep]

        proposals = np.zeros(len(self.agents), dtype=float)
        successes = np.zeros(len(self.agents), dtype=float)
        trace: list[dict[str, Any]] = []
        repair_totals = RepairInfo()
        generation = 0
        stalls = 0

        while obj.remaining > 0 and stalls < 50:
            generation += 1
            total = max(1.0, proposals.sum())
            if self.adaptive_allocation and len(self.agents) > 1 and generation > 3:
                c = float(self.cfg.get("ucb_exploration", 0.5))
                ucb = (successes + 1.0) / (proposals + 2.0) + c * np.sqrt(
                    np.log(total + 2.0) / (proposals + 1.0)
                )
                base = np.ones(len(self.agents), dtype=int) * int(
                    self.cfg.get("minimum_agent_proposals", 1)
                )
                batch_target = max(len(self.agents), min(18, obj.remaining))
                remaining_alloc = max(0, batch_target - int(base.sum()))
                allocation = base + rng.multinomial(remaining_alloc, ucb / ucb.sum())
            else:
                batch_target = max(len(self.agents), min(18, obj.remaining))
                allocation = np.ones(len(self.agents), dtype=int) * (batch_target // len(self.agents))
                allocation[: batch_target % len(self.agents)] += 1

            old_keys = {ObjectiveCache.key(d) for d in archive}
            children: list[np.ndarray] = []
            child_agents: list[int] = []
            before_eval = obj.evaluations

            for a_idx, (agent, count) in enumerate(zip(self.agents, allocation)):
                for _ in range(int(count)):
                    if obj.remaining <= 0:
                        break
                    parent = self._choose_parent(archive, archive_values, a_idx, rng)
                    if agent.name == "explorer" and len(archive) > 1:
                        mate = archive[int(rng.integers(0, len(archive)))]
                        mask = rng.random((self.problem.T, 1, 1)) < 0.5
                        seed_child = np.where(mask, parent, mate).copy()
                        seed_child = self.problem.mutate_random(
                            seed_child, rng, n_changes=int(rng.integers(1, max_mut + 1))
                        )
                        repaired, info = self.problem.repair(
                            seed_child,
                            rng,
                            attempts=repair_attempts,
                            mode=self.repair_mode,
                            return_info=True,
                        )
                        start_eval = obj.evaluations
                        if repaired is not None:
                            try:
                                obj(repaired)
                            except RuntimeError:
                                repaired = None
                        outcome_design = repaired
                        outcome_candidates = [] if repaired is None else [repaired]
                        evals_used = obj.evaluations - start_eval
                    else:
                        outcome = agent.propose(
                            self.problem,
                            parent,
                            obj,
                            rng,
                            max_mut,
                            self.repair_mode,
                            repair_attempts,
                        )
                        outcome_design = outcome.design
                        outcome_candidates = outcome.candidates
                        info = outcome.repair_info
                        evals_used = outcome.evaluations
                    for field in ("clipped", "duplicates", "plausibility", "dominance", "attempts"):
                        setattr(
                            repair_totals,
                            field,
                            getattr(repair_totals, field) + getattr(info, field),
                        )
                    repair_totals.success = repair_totals.success or info.success
                    produced = outcome_candidates if outcome_candidates else ([] if outcome_design is None else [outcome_design])
                    proposals[a_idx] += max(1, len(produced))
                    for produced_design in produced:
                        children.append(produced_design)
                        child_agents.append(a_idx)
                    if obj.remaining <= 0:
                        break

            if not children:
                stalls += 1
                if obj.remaining > 0:
                    d = self.problem.random_design(rng)
                    try:
                        obj(d)
                        children = [d]
                        child_agents = [len(self.agents) - 1]
                    except RuntimeError:
                        pass
            else:
                stalls = 0

            if children:
                combined = archive + children
                combined_values = np.vstack([obj(d) for d in combined])
                keep = environmental_selection(combined_values, min(archive_size, len(combined)))
                new_archive = [combined[i] for i in keep]
                new_values = combined_values[keep]
                retained_keys = {ObjectiveCache.key(d) for d in new_archive}
                for d, a_idx in zip(children, child_agents):
                    key = ObjectiveCache.key(d)
                    if key in retained_keys and key not in old_keys:
                        successes[a_idx] += 1.0
                archive, archive_values = new_archive, new_values

            nd = nondominated_indices(archive_values)
            nd_values = archive_values[nd]
            selected = nd_values[compromise_index(nd_values)]
            trace.append(
                {
                    "generation": generation,
                    "evaluations": obj.evaluations,
                    "new_evaluations": obj.evaluations - before_eval,
                    "archive_size": len(archive),
                    "nondominated": len(nd),
                    "hypervolume": hypervolume_mc(nd_values, samples=5000, seed=5000 + generation),
                    **{name: selected[i] for i, name in enumerate(self.problem.objective_names)},
                    **{f"alloc_{agent.name}": int(allocation[i]) for i, agent in enumerate(self.agents)},
                    **{f"proposals_{agent.name}": float(proposals[i]) for i, agent in enumerate(self.agents)},
                    **{f"success_{agent.name}": float(successes[i]) for i, agent in enumerate(self.agents)},
                }
            )

        nd = nondominated_indices(archive_values)
        nd_designs = [archive[i] for i in nd]
        nd_values = archive_values[nd]
        idx = compromise_index(nd_values)
        return SearchResult(
            nd_designs[idx],
            nd_values[idx],
            nd_designs,
            nd_values,
            trace,
            obj.evaluations,
            metadata={
                "adaptive_allocation": self.adaptive_allocation,
                "include_explorer": self.include_explorer,
                "repair_mode": self.repair_mode,
                "use_specialists": self.use_specialists,
                "proposals": proposals.tolist(),
                "successes": successes.tolist(),
                **repair_totals.as_dict(),
            },
        )


class NSGA2Search:
    """Budget-matched NSGA-II with the same crossover, mutation, and repair space."""

    def __init__(self, problem: ChoiceDesignProblem, cfg: dict, repair_mode: str = "targeted"):
        self.problem = problem
        self.cfg = cfg
        self.repair_mode = repair_mode

    def run(self, seed: int, prior_draws: np.ndarray, prior_mean: np.ndarray) -> SearchResult:
        rng = np.random.default_rng(seed)
        budget = int(self.cfg["evaluation_budget"])
        obj = ObjectiveCache(self.problem, prior_draws, prior_mean, budget)
        pop_n = min(int(self.cfg["population_size"]), budget)
        max_mut = int(self.cfg.get("max_mutations", 3))
        repair_attempts = int(self.cfg.get("repair_attempts", 30))
        pop = [self.problem.random_design(rng) for _ in range(pop_n)]
        values = np.vstack([obj(d) for d in pop])
        trace: list[dict[str, Any]] = []
        generation = 0
        while obj.remaining > 0:
            generation += 1
            offspring: list[np.ndarray] = []
            attempts = 0
            while obj.remaining > 0 and len(offspring) < pop_n and attempts < pop_n * 20:
                attempts += 1
                a, b = rng.choice(len(pop), size=2, replace=False)
                p1, p2 = pop[a], pop[b]
                mask = rng.random((self.problem.T, 1, 1)) < 0.5
                child = np.where(mask, p1, p2).copy()
                child = self.problem.mutate_random(
                    child, rng, n_changes=int(rng.integers(1, max_mut + 1))
                )
                child = self.problem.repair(
                    child, rng, attempts=repair_attempts, mode=self.repair_mode
                )
                if child is None:
                    continue
                try:
                    obj(child)
                except RuntimeError:
                    break
                offspring.append(child)
            if not offspring:
                break
            combined = pop + offspring
            cv = np.vstack([obj(d) for d in combined])
            keep = environmental_selection(cv, pop_n)
            pop = [combined[i] for i in keep]
            values = cv[keep]
            nd = nondominated_indices(values)
            trace.append(
                {
                    "generation": generation,
                    "evaluations": obj.evaluations,
                    "archive_size": len(pop),
                    "nondominated": len(nd),
                    "hypervolume": hypervolume_mc(values[nd], samples=5000, seed=6000 + generation),
                }
            )
        nd = nondominated_indices(values)
        nd_designs = [pop[i] for i in nd]
        nd_values = values[nd]
        idx = compromise_index(nd_values)
        return SearchResult(nd_designs[idx], nd_values[idx], nd_designs, nd_values, trace, obj.evaluations)


class MOEADSearch:
    """MOEA/D baseline using Tchebycheff decomposition and neighborhood mating."""

    def __init__(self, problem: ChoiceDesignProblem, cfg: dict, repair_mode: str = "targeted"):
        self.problem = problem
        self.cfg = cfg
        self.repair_mode = repair_mode

    def run(self, seed: int, prior_draws: np.ndarray, prior_mean: np.ndarray) -> SearchResult:
        rng = np.random.default_rng(seed)
        budget = int(self.cfg["evaluation_budget"])
        obj = ObjectiveCache(self.problem, prior_draws, prior_mean, budget)
        pop_n = min(int(self.cfg["population_size"]), budget)
        m = len(self.problem.objective_names)
        weights = rng.dirichlet(np.ones(m), size=pop_n)
        # Include objective-axis directions explicitly.
        for i in range(min(m, pop_n)):
            weights[i] = 1e-4
            weights[i, i] = 1.0
            weights[i] /= weights[i].sum()
        dist = np.linalg.norm(weights[:, None, :] - weights[None, :, :], axis=2)
        neigh_n = min(int(self.cfg.get("moead_neighborhood", 8)), pop_n)
        neighborhoods = np.argsort(dist, axis=1)[:, :neigh_n]
        pop = [self.problem.random_design(rng) for _ in range(pop_n)]
        values = np.vstack([obj(d) for d in pop])
        ideal = np.min(values, axis=0)
        nadir = np.max(values, axis=0)
        archive = pop.copy()
        archive_values = values.copy()
        trace: list[dict[str, Any]] = []
        generation = 0
        max_mut = int(self.cfg.get("max_mutations", 3))
        repair_attempts = int(self.cfg.get("repair_attempts", 30))

        def scalar(v: np.ndarray, w: np.ndarray) -> float:
            z = (v - ideal) / np.maximum(nadir - ideal, 1e-12)
            return float(np.max(w * np.abs(z)))

        while obj.remaining > 0:
            generation += 1
            order = rng.permutation(pop_n)
            batch_designs: list[np.ndarray] = []
            batch_values: list[np.ndarray] = []
            for i in order:
                if obj.remaining <= 0:
                    break
                pool = neighborhoods[i]
                a, b = rng.choice(pool, size=2, replace=True)
                mask = rng.random((self.problem.T, 1, 1)) < 0.5
                child = np.where(mask, pop[int(a)], pop[int(b)]).copy()
                child = self.problem.mutate_random(
                    child, rng, n_changes=int(rng.integers(1, max_mut + 1))
                )
                child = self.problem.repair(
                    child, rng, attempts=repair_attempts, mode=self.repair_mode
                )
                if child is None:
                    continue
                try:
                    v = obj(child)
                except RuntimeError:
                    break
                ideal = np.minimum(ideal, v)
                nadir = np.maximum(nadir, v)
                for j in neighborhoods[i]:
                    if scalar(v, weights[int(j)]) <= scalar(values[int(j)], weights[int(j)]):
                        pop[int(j)] = child.copy()
                        values[int(j)] = v
                batch_designs.append(child)
                batch_values.append(v)
            if batch_designs:
                combined_designs = archive + batch_designs
                combined_values = np.vstack([archive_values, np.vstack(batch_values)])
                keep = environmental_selection(combined_values, int(self.cfg["archive_size"]))
                archive = [combined_designs[k] for k in keep]
                archive_values = combined_values[keep]
            nd = nondominated_indices(archive_values)
            trace.append(
                {
                    "generation": generation,
                    "evaluations": obj.evaluations,
                    "archive_size": len(archive),
                    "nondominated": len(nd),
                    "hypervolume": hypervolume_mc(archive_values[nd], samples=5000, seed=7000 + generation),
                }
            )
        nd = nondominated_indices(archive_values)
        nd_designs = [archive[i] for i in nd]
        nd_values = archive_values[nd]
        idx = compromise_index(nd_values)
        return SearchResult(nd_designs[idx], nd_values[idx], nd_designs, nd_values, trace, obj.evaluations)
