from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from choice_design.algorithms import ObjectiveCache
from choice_design.messaging import PriceBoard, Probe, classify, post_messages, score
from choice_design.pareto import OBJECTIVE_LOWER, OBJECTIVE_UPPER
from choice_design.problem import ChoiceDesignProblem


def setup(budget):
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text())
    p = ChoiceDesignProblem(cfg["problem"], cfg["prior"], cfg["difficulty"])
    draws = p.sample_prior_draws(3, n=16)
    cache = ObjectiveCache(p, draws, p.theta_prior_mean, budget)
    parent = p.random_design(np.random.default_rng(0))
    return p, cache, parent


def test_budget_never_exceeded_and_delta_shape():
    p, cache, parent = setup(7)
    pv = cache(parent)
    probes = post_messages(p, parent, pv, cache, list(range(6)), np.random.default_rng(1), 2, 2, 10)
    assert cache.evaluations <= 7
    assert all(pr.delta.shape == (6,) for pr in probes)


def test_delta_is_child_minus_parent():
    p, cache, parent = setup(40)
    pv = cache(parent)
    probes = post_messages(p, parent, pv, cache, [0, 5], np.random.default_rng(2), 2, 2, 10)
    assert probes
    for pr in probes:
        assert np.allclose(pr.delta, cache(pr.child) - pv)


def _probe(delta):
    return Probe(cell=(0, 0, 0), level=0, child=np.zeros((1, 1, 1), dtype=int), delta=np.array(delta, float))


def test_classify_consensual_contested_and_dropped():
    good = _probe([-0.1] * 6)
    trade = _probe([-0.1, 0.1, 0, 0, 0, 0])
    bad = _probe([0.1] * 6)
    cons, cont = classify([good, trade, bad], tolerance=0.02)
    assert cons == [good] and cont == [trade]


def test_price_board_moves_weight_to_lagging_objective():
    board = PriceBoard(6, step=0.5, floor=0.02)
    lo, hi = OBJECTIVE_LOWER, OBJECTIVE_UPPER
    front = np.tile(lo + 0.1 * (hi - lo), (10, 1))
    front[5:, 3] = lo[3] + 0.9 * (hi[3] - lo[3])
    front[0, 3] = lo[3]
    for _ in range(5):
        board.update(front, lo, hi)
    assert np.all(board.prices >= 0.02 - 1e-12) and abs(board.prices.sum() - 1) < 1e-9
    assert int(np.argmax(board.prices)) == 3


def test_score_prefers_improving_priced_objective():
    pr = np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
    a = _probe([-0.05, 0, 0, 0, 0, 0])
    b = _probe([0, -0.05, 0, 0, 0, 0])
    assert score(a, pr, OBJECTIVE_LOWER, OBJECTIVE_UPPER) > score(b, pr, OBJECTIVE_LOWER, OBJECTIVE_UPPER)
