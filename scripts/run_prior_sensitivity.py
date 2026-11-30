from __future__ import annotations

"""Run both prior-sample-size and prior-distribution robustness experiments."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from choice_design.experiments import (  # noqa: E402
    load_config,
    prior_distribution_stress,
    prior_draw_sensitivity,
    write_summary_json,
)

cfg = load_config(ROOT / "config" / "default.yaml")
out = ROOT / "results_strengthened"
prior_draw_sensitivity(cfg, out)
prior_distribution_stress(cfg, out)
write_summary_json(cfg, out)
print(out)
