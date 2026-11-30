from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from choice_design.experiments import run_method
from choice_design.problem import ChoiceDesignProblem


def load():
    cfg = yaml.safe_load((ROOT / "config" / "scenario_b.yaml").read_text())
    return cfg, ChoiceDesignProblem(cfg["problem"], cfg["prior"], cfg["difficulty"])


def test_scenario_b_designs_feasible_with_six_objectives():
    cfg, p = load()
    assert (p.T, p.J, p.P) == (16, 4, 6)
    draws = p.sample_prior_draws(3, n=16)
    rng = np.random.default_rng(0)
    for _ in range(20):
        d = p.random_design(rng)
        assert p.is_feasible(d)
        v = p.objectives(d, draws, p.theta_prior_mean).as_array()
        assert v.shape == (6,) and np.all(np.isfinite(v))


def test_snm_runs_on_scenario_b():
    cfg, p = load()
    cfg["algorithm"]["evaluation_budget"] = 100
    draws = p.sample_prior_draws(3, n=16)
    res = run_method(p, cfg, "SNMMAS", 0, draws, p.theta_prior_mean)
    assert res.evaluations <= 100 and len(res.archive_designs) >= 1
