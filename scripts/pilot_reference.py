"""Pilot: pooled reference front and per-scenario reporting bounds (tuning seeds 1000-1004)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from choice_design.snm_experiments import METHOD_ORDER, pilot_bounds, run_jobs, save_bounds

PILOT_SEEDS = range(1000, 1005)
SCENARIOS = {"a": "default.yaml", "b": "scenario_b.yaml"}

if __name__ == "__main__":
    out = ROOT / "results_pilot"
    out.mkdir(exist_ok=True)
    for tag, name in SCENARIOS.items():
        jobs = [
            {"scenario": str(ROOT / "config" / name), "method": m, "seed": s}
            for s in PILOT_SEEDS for m in METHOD_ORDER if m != "RandomFeasible"
        ]
        results = run_jobs(jobs)
        lo, hi = pilot_bounds(results)
        save_bounds(out / f"bounds_{tag}.json", lo, hi)
        print(tag, "lower", lo.round(4), "upper", hi.round(4), flush=True)
