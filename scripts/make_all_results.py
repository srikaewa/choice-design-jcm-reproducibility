from __future__ import annotations

"""Run the complete strengthened experiment and paper-asset pipeline.

This file is retained as the one-command compatibility entry point.  It now
runs the authoritative strengthened study rather than the earlier four-objective
prototype.
"""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from choice_design.experiments import (  # noqa: E402
    ablation_study,
    difficulty_sensitivity,
    heterogeneity_stress,
    load_config,
    main_benchmark,
    prior_distribution_stress,
    prior_draw_sensitivity,
    scaling_study,
    write_summary_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the strengthened journal study")
    parser.add_argument("--skip-experiments", action="store_true", help="Reuse existing CSV/NPY results")
    parser.add_argument("--skip-assets", action="store_true", help="Do not regenerate LaTeX tables/figures")
    args = parser.parse_args()

    cfg = load_config(ROOT / "config" / "default.yaml")
    medium = load_config(ROOT / "config" / "medium.yaml")
    out = ROOT / "results_strengthened"
    (out / "tables").mkdir(parents=True, exist_ok=True)

    if not args.skip_experiments:
        main_benchmark(cfg, out)
        ablation_study(cfg, out)
        prior_draw_sensitivity(cfg, out)
        difficulty_sensitivity(cfg, out)
        prior_distribution_stress(cfg, out)
        scaling_study(cfg, medium, out)
        heterogeneity_stress(cfg, out)
        write_summary_json(cfg, out)

    if not args.skip_assets:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_strengthened_paper_assets.py")], check=True)

    print(f"Authoritative results: {out}")
    print("Compile the paper with: cd paper && latexmk -pdf -interaction=nonstopmode main.tex")


if __name__ == "__main__":
    main()
