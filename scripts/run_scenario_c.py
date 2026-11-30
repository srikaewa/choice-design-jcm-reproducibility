"""Scenario C (semi-empirical Swissmetro priors): pilot bounds, then the frozen final run.

Method, constants and protocol are unchanged from scenarios A and B. Seeds are new:
pilot 6000-6004, final 7000-7023 (disjoint from every earlier block). Output: results_snm_c/.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_snm_experiments as R
from choice_design.snm_experiments import METHOD_ORDER, pilot_bounds, run_jobs, save_bounds

PILOT = list(range(6000, 6005))
FINAL = list(range(7000, 7024))
EARLIER = set(range(1000, 1005)) | set(range(2000, 2010)) | set(range(3000, 3024)) | set(range(4000, 4024)) | set(range(5000, 5024))
assert not (set(PILOT) | set(FINAL)) & EARLIER and not set(PILOT) & set(FINAL)

if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    scen = str(ROOT / "config" / "scenario_c.yaml")
    bpath = ROOT / "results_pilot" / "bounds_c.json"
    if smoke or not bpath.exists():
        jobs = [{"scenario": scen, "method": m, "seed": s, "budget": 100 if smoke else None}
                for s in (PILOT[:1] if smoke else PILOT) for m in METHOD_ORDER if m != "RandomFeasible"]
        lo, hi = pilot_bounds(run_jobs(jobs, 22))
        if not smoke:
            save_bounds(bpath, lo, hi)
        print("bounds", lo.round(4), hi.round(4), flush=True)
    if smoke:
        sys.exit(0)
    R.run_scenario("c", "scenario_c.yaml", FINAL, ROOT / "results_snm_c", workers=22)
