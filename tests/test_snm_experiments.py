from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from choice_design.pareto import OBJECTIVE_LOWER, OBJECTIVE_UPPER
from choice_design.snm_experiments import pilot_bounds, run_job, save_bounds, load_bounds


def test_run_job_returns_six_objective_external_archive(tmp_path):
    out = run_job({"scenario": str(ROOT / "config" / "default.yaml"), "method": "SNMMAS", "seed": 0, "budget": 80})
    assert out["ext_archive"].shape[1] == 6 and out["evaluations"] <= 80
    assert out["selected_ext"].shape == (6,)


def test_bounds_roundtrip_and_pilot_bounds(tmp_path):
    saved = (OBJECTIVE_LOWER.copy(), OBJECTIVE_UPPER.copy())
    try:
        res = [{"ext_archive": np.array([[0.2, 0.3] * 3, [0.3, 0.2] * 3])}]
        lo, hi = pilot_bounds(res)
        assert np.all(lo <= 0.2) and np.all(hi >= 0.3)
        save_bounds(tmp_path / "b.json", lo, hi)
        load_bounds(tmp_path / "b.json")
        assert np.allclose(OBJECTIVE_LOWER, lo) and np.allclose(OBJECTIVE_UPPER, hi)
    finally:
        OBJECTIVE_LOWER[:], OBJECTIVE_UPPER[:] = saved
