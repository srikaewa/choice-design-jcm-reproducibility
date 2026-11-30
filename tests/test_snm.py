from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from choice_design.problem import ChoiceDesignProblem
from choice_design.snm import SNMMultiAgentSearch


def setup():
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text())
    p = ChoiceDesignProblem(cfg["problem"], cfg["prior"], cfg["difficulty"])
    draws = p.sample_prior_draws(3, n=16)
    return cfg, p, draws


def run(budget, seed=1, **flags):
    cfg, p, draws = setup()
    acfg = {**cfg["algorithm"], "snm": cfg["snm"], "evaluation_budget": budget}
    return p, SNMMultiAgentSearch(p, acfg, **flags).run(seed, draws, p.theta_prior_mean)


def test_budget_archive_feasible_six_objectives():
    p, res = run(120)
    assert res.evaluations <= 120
    assert res.archive_objectives.shape[1] == 6 and len(res.archive_designs) >= 1
    assert all(p.is_feasible(d) for d in res.archive_designs)
    assert res.metadata["probes"] > 0


def test_same_seed_is_deterministic():
    _, a = run(100, seed=5)
    _, b = run(100, seed=5)
    assert np.array_equal(a.archive_objectives, b.archive_objectives)


@pytest.mark.parametrize("flags", [
    dict(use_prices=False), dict(use_conflict=False), dict(shuffle_messages=True),
])
def test_ablation_variants_complete(flags):
    _, res = run(100, **flags)
    assert res.evaluations <= 100 and len(res.archive_designs) >= 1


def test_budget_equal_to_population_returns():
    cfg, _, _ = setup()
    _, res = run(cfg["algorithm"]["population_size"])
    assert len(res.archive_designs) >= 1


def test_diverse_price_plans_run_within_budget():
    cfg, p, draws = setup()
    acfg = {**cfg["algorithm"], "evaluation_budget": 150,
            "snm": {**cfg["snm"], "composites_per_round": 5, "price_concentration": 10.0}}
    res = SNMMultiAgentSearch(p, acfg).run(2, draws, p.theta_prior_mean)
    assert res.evaluations <= 150 and res.metadata["composites"] > 0


def test_niche_selection_unique_and_keeps_axis_best():
    from choice_design.snm import niche_selection
    rng = np.random.default_rng(0)
    v = rng.random((30, 6))
    lo, hi = np.zeros(6), np.ones(6)
    w = np.vstack([np.eye(6) * 0.999 + 0.0002, rng.dirichlet(np.ones(6), size=10)])
    idx = niche_selection(v, np.maximum(w, 1e-3), lo, hi, 12)
    assert len(idx) == len(set(idx.tolist())) <= 12
    assert int(np.argmin(v[:, 0])) in idx.tolist()


def test_niching_archive_run_completes():
    cfg, p, draws = setup()
    acfg = {**cfg["algorithm"], "evaluation_budget": 150, "snm": {**cfg["snm"], "archive": "niching"}}
    res = SNMMultiAgentSearch(p, acfg).run(3, draws, p.theta_prior_mean)
    assert res.evaluations <= 150 and len(res.archive_designs) >= 1


def test_archive_scaling_search_ignores_reporting_box():
    from choice_design.pareto import OBJECTIVE_LOWER, OBJECTIVE_UPPER
    cfg, p, draws = setup()
    acfg = {**cfg["algorithm"], "evaluation_budget": 120, "snm": {**cfg["snm"], "scaling": "archive"}}
    a = SNMMultiAgentSearch(p, acfg).run(7, draws, p.theta_prior_mean)
    saved = (OBJECTIVE_LOWER.copy(), OBJECTIVE_UPPER.copy())
    try:
        OBJECTIVE_LOWER[:] = 0.0
        OBJECTIVE_UPPER[:] = [5, 5, 5, 5, 5, 50]
        b = SNMMultiAgentSearch(p, acfg).run(7, draws, p.theta_prior_mean)
    finally:
        OBJECTIVE_LOWER[:], OBJECTIVE_UPPER[:] = saved
    assert np.array_equal(a.archive_objectives, b.archive_objectives)


def test_probes_only_variant_spends_no_composites():
    cfg, p, draws = setup()
    acfg = {**cfg["algorithm"], "evaluation_budget": 120, "snm": {**cfg["snm"], "composites_per_round": 0}}
    res = SNMMultiAgentSearch(p, acfg).run(1, draws, p.theta_prior_mean)
    assert res.metadata["composites"] == 0 and res.metadata["probes"] > 0
