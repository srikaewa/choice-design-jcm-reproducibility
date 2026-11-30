from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from choice_design.algorithms import ParetoCoordinatedMultiAgentSearch
from choice_design.baselines import coordinate_exchange_search, random_budget_search
from choice_design.mnl import estimate_mnl, simulate_counts
from choice_design.experiments import paired_bootstrap_diff
from choice_design.pareto import OBJECTIVE_LOWER, OBJECTIVE_UPPER, compromise_index
from choice_design.problem import ChoiceDesignProblem


def config():
    return yaml.safe_load((ROOT / "config" / "default.yaml").read_text())


def problem():
    cfg = config()
    return ChoiceDesignProblem(cfg["problem"], cfg["prior"], cfg["difficulty"])


def test_feasible_random_design_and_six_objectives():
    p = problem()
    d = p.random_design(np.random.default_rng(1))
    assert d.shape == (12, 3, 3)
    assert p.is_feasible(d)
    draws = p.sample_prior_draws(3, n=32)
    vals = p.objectives(d, draws, p.theta_prior_mean).as_array()
    assert vals.shape == (6,)
    assert np.all(np.isfinite(vals))
    assert np.all(vals >= 0)


def test_targeted_repair_restores_feasibility():
    p = problem()
    rng = np.random.default_rng(2)
    d = p.random_design(rng)
    d[1] = d[0]  # force a duplicate task
    repaired, info = p.repair(d, rng, attempts=30, mode="targeted", return_info=True)
    assert repaired is not None
    assert info.success
    assert p.is_feasible(repaired)


def test_ew_criterion_is_finite():
    p = problem()
    d = p.random_design(np.random.default_rng(3))
    draws = p.sample_prior_draws(4, n=32)
    value = p.ew_d_error(d, draws)
    assert np.isfinite(value)
    assert value > 0


def test_declared_candidate_budgets_are_enforced():
    cfg = config()
    cfg["algorithm"] = dict(cfg["algorithm"])
    cfg["algorithm"]["evaluation_budget"] = 80
    cfg["algorithm"]["population_size"] = 20
    cfg["algorithm"]["archive_size"] = 20
    p = ChoiceDesignProblem(cfg["problem"], cfg["prior"], cfg["difficulty"])
    draws = p.sample_prior_draws(5, n=16)
    mean = p.theta_prior_mean

    random_result = random_budget_search(p, cfg["algorithm"], 6, draws, mean)
    ce_result = coordinate_exchange_search(p, cfg["algorithm"], 7, draws, mean, target="ew")
    pcmas_result = ParetoCoordinatedMultiAgentSearch(p, cfg["algorithm"]).run(8, draws, mean)

    assert random_result.evaluations == 80
    assert ce_result.evaluations == 80
    assert pcmas_result.evaluations == 80


def test_unpenalized_mnl_estimator_recovers_large_sample():
    p = problem()
    d = p.random_design(np.random.default_rng(9))
    counts = simulate_counts(p, d, p.theta_true, 100000, 10)
    est, conv, _ = estimate_mnl(p, d, counts)
    assert conv
    assert np.max(np.abs(est - p.theta_true)) < 0.08


def test_raw_and_scaled_utilities_are_equivalent():
    p = problem()
    raw = np.array([-0.06, -0.02, -0.08])
    scaled = raw * p.scales
    x = np.array([20.0, 80.0, 3.0])
    assert np.isclose(raw @ x, scaled @ (x / p.scales))
    assert np.allclose(p.theta_true[: p.K], scaled)


def test_compromise_uses_declared_common_bounds_and_deterministic_ties():
    values = np.array([
        [0.11, 0.50, 0.10, 0.40, 0.60, 1.50],
        [0.20, 0.20, 0.01, 0.10, 0.10, 0.20],
    ])
    assert compromise_index(values) == 1
    assert np.allclose(OBJECTIVE_LOWER, [0.10, 0.12, 0, 0, 0, 0])
    assert np.allclose(OBJECTIVE_UPPER, [0.38, 0.52, 0.12, 0.45, 0.65, 2.0])
    assert compromise_index(np.vstack([values[1], values[1]])) == 0


def test_cluster_bootstrap_retains_response_clusters():
    rows = []
    for seed, offset in enumerate([0.0, 10.0]):
        for rep in range(5):
            rows.extend([
                {"search_seed": seed, "response_rep": rep, "method": "A", "ase": offset + rep},
                {"search_seed": seed, "response_rep": rep, "method": "B", "ase": 0.0},
            ])
    mean, lo, hi = paired_bootstrap_diff(__import__("pandas").DataFrame(rows), "ase", "A", "B", 200, 17)
    assert mean == 7.0
    assert lo >= 2.0
    assert hi <= 12.0


import pytest
from choice_design.experiments import METHODS, SNM_VARIANTS, run_method


@pytest.mark.parametrize("method", METHODS + SNM_VARIANTS)
def test_every_method_runs_on_six_objectives(method):
    cfg = config()
    cfg["algorithm"]["evaluation_budget"] = 60
    p = problem()
    draws = p.sample_prior_draws(3, n=16)
    res = run_method(p, cfg, method, 0, draws, p.theta_prior_mean)
    assert res.evaluations <= 60
    assert res.archive_objectives.shape[1] == 6


def test_holm_adjust():
    from choice_design.experiments import holm_adjust
    assert np.allclose(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
