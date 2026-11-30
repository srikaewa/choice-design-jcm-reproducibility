from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from choice_design.problem import ChoiceDesignProblem, VOT_SE_CAP


def problem():
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text())
    return ChoiceDesignProblem(cfg["problem"], cfg["prior"], cfg["difficulty"])


def test_six_objectives_finite_nonnegative():
    p = problem()
    d = p.random_design(np.random.default_rng(1))
    draws = p.sample_prior_draws(3, n=32)
    vals = p.objectives(d, draws, p.theta_prior_mean).as_array()
    assert vals.shape == (6,)
    assert np.all(np.isfinite(vals)) and np.all(vals >= 0)


def test_vot_se_matches_numeric_delta_method():
    p = problem()
    d = p.random_design(np.random.default_rng(2))
    theta = p.theta_prior_mean.copy()
    got = p.vot_relative_ses(d, theta[None, :])[0]
    info = p.fisher_information(d, theta)
    cov = np.linalg.inv(info + 1e-9 * np.eye(p.P))
    f = lambda th: np.log(th[0] / th[1])
    g = np.zeros(p.P)
    for i in range(p.P):
        e = np.zeros(p.P)
        e[i] = 1e-6
        g[i] = (f(theta + e) - f(theta - e)) / 2e-6
    assert abs(got - np.sqrt(g @ cov @ g)) / got < 1e-6


def test_near_zero_cost_coefficient_is_capped():
    p = problem()
    d = p.random_design(np.random.default_rng(3))
    theta = p.theta_prior_mean.copy()
    theta[1] = 1e-9
    assert p.vot_relative_ses(d, theta[None, :])[0] == VOT_SE_CAP


def test_identical_tasks_do_not_give_nan():
    p = problem()
    d = p.random_design(np.random.default_rng(4))
    d[:] = d[0]
    v = p.vot_relative_ses(d, p.theta_prior_mean[None, :])[0]
    assert np.isfinite(v) and 0 <= v <= VOT_SE_CAP


def test_vot_abs_log_error():
    p = problem()
    t = p.theta_true.copy()
    assert p.vot_abs_log_error(t, t) == 0.0
    e = t.copy()
    e[1] *= 2.0
    assert abs(p.vot_abs_log_error(e, t) - np.log(2.0)) < 1e-12


def test_vot_sign_reversed():
    p = problem()
    t = p.theta_true.copy()
    assert not p.vot_sign_reversed(t, t)
    e = t.copy()
    e[1] *= -1.0
    assert p.vot_sign_reversed(e, t)
    assert abs(p.vot_abs_log_error(e, t)) < 1e-12
