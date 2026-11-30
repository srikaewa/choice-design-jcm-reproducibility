from __future__ import annotations

import argparse
from pathlib import Path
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
    parser = argparse.ArgumentParser(description="Run strengthened choice-design experiments")
    parser.add_argument(
        "--stage",
        choices=["all", "main", "ablation", "prior_draws", "difficulty", "prior_stress", "scaling", "heterogeneity"],
        default="all",
    )
    args = parser.parse_args()
    cfg = load_config(ROOT / "config" / "default.yaml")
    medium = load_config(ROOT / "config" / "medium.yaml")
    out = ROOT / "results_strengthened"
    (out / "tables").mkdir(parents=True, exist_ok=True)

    if args.stage in {"all", "main"}:
        main_benchmark(cfg, out)
    if args.stage in {"all", "ablation"}:
        ablation_study(cfg, out)
    if args.stage in {"all", "prior_draws"}:
        prior_draw_sensitivity(cfg, out)
    if args.stage in {"all", "difficulty"}:
        difficulty_sensitivity(cfg, out)
    if args.stage in {"all", "prior_stress"}:
        prior_distribution_stress(cfg, out)
    if args.stage in {"all", "scaling"}:
        scaling_study(cfg, medium, out)
    if args.stage in {"all", "heterogeneity"}:
        heterogeneity_stress(cfg, out)
    write_summary_json(cfg, out)
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
