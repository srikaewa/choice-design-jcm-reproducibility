"""Merge independently executed main-benchmark seed chunks reproducibly."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from choice_design.experiments import METHODS, paired_bootstrap_diff  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("chunks", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results_strengthened")
    args = parser.parse_args()
    out = args.output
    (out / "tables").mkdir(parents=True, exist_ok=True)

    names = ["main_design_runs.csv", "main_estimation_runs.csv", "main_archive_quality_runs.csv"]
    merged: dict[str, pd.DataFrame] = {}
    for name in names:
        frames = [pd.read_csv(chunk / "tables" / name) for chunk in args.chunks]
        key = ["search_seed", "method"] if name != "main_estimation_runs.csv" else ["search_seed", "response_rep", "method"]
        merged[name] = pd.concat(frames, ignore_index=True).drop_duplicates(key).sort_values(key).reset_index(drop=True)
        merged[name].to_csv(out / "tables" / name, index=False)

    design = merged["main_design_runs.csv"]
    estimation = merged["main_estimation_runs.csv"]
    archive = merged["main_archive_quality_runs.csv"]
    numeric_design = [
        "point_d_error", "test_bayes_d", "test_tail_d", "test_q90_d", "difficulty",
        "level_imbalance", "correlation", "max_abs_correlation", "correlation_condition_number",
        "correlation_min_eigenvalue", "correlation_constant_columns", "evaluations", "wall_seconds",
        "archive_size", "train_hv_auc",
    ]
    dsum = design.groupby("method", sort=False)[numeric_design].agg(["mean", "std"]).reset_index()
    dsum.columns = ["method" if c[0] == "method" else f"{c[0]}_{c[1]}" for c in dsum.columns]
    dsum.to_csv(out / "tables" / "main_design_summary.csv", index=False)

    asum = archive.groupby("method", sort=False).agg(
        test_hypervolume_mean=("test_hypervolume", "mean"),
        test_hypervolume_std=("test_hypervolume", "std"),
        test_igd_plus_mean=("test_igd_plus", "mean"),
        test_igd_plus_std=("test_igd_plus", "std"),
        test_additive_epsilon_mean=("test_additive_epsilon", "mean"),
        test_additive_epsilon_std=("test_additive_epsilon", "std"),
        archive_size_mean=("archive_size", "mean"),
    ).reset_index()
    asum.to_csv(out / "tables" / "main_archive_quality_summary.csv", index=False)

    est_summary = []
    slope_names = ["time", "cost", "reliability"]
    asc_names = ["bus", "rail"]
    for method, group in estimation.groupby("method", sort=False):
        row = {
            "method": method,
            "convergence_rate": group["converged"].mean(),
            "mean_iterations": group["iterations"].mean(),
            "rmse_all_scaled": (group["ase_scaled"].mean()) ** 0.5,
        }
        for name in slope_names:
            row[f"bias_{name}"] = group[f"err_{name}"].mean()
            row[f"rmse_{name}"] = (group[f"sqerr_{name}"].mean()) ** 0.5
        for name in asc_names:
            row[f"bias_asc_{name}"] = group[f"err_asc_{name}"].mean()
            row[f"rmse_asc_{name}"] = (group[f"sqerr_asc_{name}"].mean()) ** 0.5
        est_summary.append(row)
    pd.DataFrame(est_summary).to_csv(out / "tables" / "main_estimation_summary.csv", index=False)

    differences = []
    for other in [method for method in METHODS if method != "PCMAS"]:
        mean, lo, hi = paired_bootstrap_diff(estimation, "ase_scaled", "PCMAS", other, 5000, 99)
        differences.append({
            "comparison": f"PCMAS - {other}",
            "mean_paired_ASE_difference": mean,
            "ci_2.5": lo,
            "ci_97.5": hi,
        })
    pd.DataFrame(differences).to_csv(out / "tables" / "paired_bootstrap_differences.csv", index=False)

    for chunk in args.chunks:
        for subdir in ["designs", "traces", "archives"]:
            source = chunk / subdir
            target = out / subdir
            target.mkdir(parents=True, exist_ok=True)
            for path in source.iterdir():
                if path.is_file():
                    shutil.copy2(path, target / path.name)


if __name__ == "__main__":
    main()
