from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHOD_LABELS = {
    "RandomFiltered": "Random filtered",
    "PointCE": "Point-prior CE",
    "BayesCE": "Bayesian CE",
    "NSGA2": "NSGA-II",
    "PCMAS": "PC-MAS",
}


def make_figures(results_dir: str | Path):
    out = Path(results_dir)
    figdir = out / "figures"
    figdir.mkdir(exist_ok=True)
    d = pd.read_csv(out / "tables" / "main_design_summary.csv")
    e = pd.read_csv(out / "tables" / "main_estimation_summary.csv")
    s = pd.read_csv(out / "tables" / "prior_sensitivity_summary.csv")

    order = ["RandomFiltered", "PointCE", "BayesCE", "NSGA2", "PCMAS"]
    d = d.set_index("method").loc[order].reset_index()
    e = e.set_index("method").loc[order].reset_index()

    plt.figure(figsize=(7.2, 4.2))
    x = np.arange(len(order))
    w = 0.36
    plt.bar(x - w / 2, d["bayes_d_error"], width=w, label="Bayesian D-error")
    plt.bar(x + w / 2, d["robust_d_error"], width=w, label="90th-percentile D-error")
    plt.xticks(x, [METHOD_LABELS[m] for m in order], rotation=15, ha="right")
    plt.ylabel("D-error")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(figdir / "design_efficiency.pdf")
    plt.savefig(figdir / "design_efficiency.png", dpi=220)
    plt.close()

    plt.figure(figsize=(7.2, 4.2))
    plt.bar(x, e["avg_all_rmse_scaled"])
    plt.xticks(x, [METHOD_LABELS[m] for m in order], rotation=15, ha="right")
    plt.ylabel("Average parameter RMSE (scaled space)")
    plt.tight_layout()
    plt.savefig(figdir / "estimation_rmse.pdf")
    plt.savefig(figdir / "estimation_rmse.png", dpi=220)
    plt.close()

    plt.figure(figsize=(7.2, 4.5))
    for method in order:
        g = s[s.method == method].sort_values("prior_scale")
        plt.plot(g["prior_scale"], g["parameter_rmse_scaled"], marker="o", label=METHOD_LABELS[method])
    plt.xlabel("Prior mean scale relative to truth")
    plt.ylabel("Parameter RMSE (scaled space)")
    plt.legend(frameon=False, ncol=2)
    plt.tight_layout()
    plt.savefig(figdir / "prior_sensitivity.pdf")
    plt.savefig(figdir / "prior_sensitivity.png", dpi=220)
    plt.close()

    # Pareto projection for the proposed method, first search seed.
    p = pd.read_csv(out / "designs" / "PCMAS_pareto_archive.csv")
    n = pd.read_csv(out / "designs" / "NSGA2_pareto_archive.csv")
    plt.figure(figsize=(7.0, 4.5))
    plt.scatter(n["bayes_d_error"], n["imbalance"], s=30, marker="x", color="tab:orange", linewidths=1.2, label="NSGA-II archive")
    plt.scatter(p["bayes_d_error"], p["imbalance"], s=36, marker="o", facecolors="none", edgecolors="tab:blue", linewidths=1.2, label="PC-MAS archive")
    plt.xlabel("Bayesian D-error")
    plt.ylabel("Level/correlation imbalance")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(figdir / "pareto_projection.pdf")
    plt.savefig(figdir / "pareto_projection.png", dpi=220)
    plt.close()

    tr = pd.read_csv(out / "traces" / "PCMAS_seed0.csv")
    tn = pd.read_csv(out / "traces" / "NSGA2_seed0.csv")
    plt.figure(figsize=(7.0, 4.2))
    plt.plot(tr["evaluations"], tr["hypervolume_normalized"], label="PC-MAS")
    plt.plot(tn["evaluations"], tn["hypervolume_normalized"], label="NSGA-II")
    plt.xlabel("Unique objective evaluations")
    plt.ylabel("Normalized Monte Carlo hypervolume")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(figdir / "convergence_hypervolume.pdf")
    plt.savefig(figdir / "convergence_hypervolume.png", dpi=220)
    plt.close()


def _fmt(v, digits=4):
    return f"{v:.{digits}f}"


def make_latex_tables(results_dir: str | Path, paper_dir: str | Path):
    out = Path(results_dir)
    pdir = Path(paper_dir) / "generated_tables"
    pdir.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(out / "tables" / "main_design_summary.csv")
    e = pd.read_csv(out / "tables" / "main_estimation_summary.csv")
    s = pd.read_csv(out / "tables" / "prior_sensitivity_summary.csv")
    paired = pd.read_csv(out / "tables" / "paired_bootstrap_differences.csv")
    order = ["RandomFiltered", "PointCE", "BayesCE", "NSGA2", "PCMAS"]
    d = d.set_index("method").loc[order]
    e = e.set_index("method").loc[order]

    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule", r"Method & Point $D$ & Bayesian $D$ & Robust $D$ & Burden & Imbalance & Eval. \\", r"\midrule"]
    for m in order:
        row = d.loc[m]
        lines.append(f"{METHOD_LABELS[m]} & {_fmt(row.point_d_error)} & {_fmt(row.bayes_d_error)} & {_fmt(row.robust_d_error)} & {_fmt(row.burden)} & {_fmt(row.imbalance)} & {row.evaluations:.0f}" + chr(92) * 2)
    lines += [r"\bottomrule", r"\end{tabular}"]
    (pdir / "main_design_table.tex").write_text("\n".join(lines), encoding="utf-8")

    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule", r"Method & Time & Cost & Reliability & ASC bus & ASC rail & Avg. scaled \\", r"\midrule"]
    for m in order:
        row = e.loc[m]
        lines.append(f"{METHOD_LABELS[m]} & {row.rmse_time:.5f} & {row.rmse_cost:.5f} & {row.rmse_reliability:.5f} & {row.rmse_asc_bus:.4f} & {row.rmse_asc_rail:.4f} & {row.avg_all_rmse_scaled:.4f}" + chr(92) * 2)
    lines += [r"\bottomrule", r"\end{tabular}"]
    (pdir / "main_rmse_table.tex").write_text("\n".join(lines), encoding="utf-8")

    lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"Comparison & Mean difference & 2.5\% & 97.5\% \\", r"\midrule"]
    for _, row in paired.iterrows():
        label = str(row["comparison"]).replace("PCMAS", "PC-MAS")
        lines.append(f"{label} & {row.mean_paired_ASE_difference:.6f} & {row['ci_2.5']:.6f} & {row['ci_97.5']:.6f}" + chr(92) * 2)
    lines += [r"\bottomrule", r"\end{tabular}"]
    (pdir / "paired_table.tex").write_text("\n".join(lines), encoding="utf-8")

    lines = [r"\begin{tabular}{llrrr}", r"\toprule", r"Prior scale & Method & Bayesian $D$ & Robust $D$ & Scaled RMSE \\", r"\midrule"]
    for scale in sorted(s.prior_scale.unique(), reverse=True):
        for m in order:
            row = s[(s.prior_scale == scale) & (s.method == m)].iloc[0]
            lines.append(f"{scale:.1f} & {METHOD_LABELS[m]} & {row.bayes_d_error:.4f} & {row.robust_d_error:.4f} & {row.parameter_rmse_scaled:.4f}" + chr(92) * 2)
    lines += [r"\bottomrule", r"\end{tabular}"]
    (pdir / "sensitivity_table.tex").write_text("\n".join(lines), encoding="utf-8")

    # Scalar macros keep narrative numbers synchronized with generated results.
    hv = {}
    for method in ["NSGA2", "PCMAS"]:
        vals = []
        for f in sorted((out / "traces").glob(f"{method}_seed*.csv")):
            vals.append(pd.read_csv(f).iloc[-1]["hypervolume_normalized"])
        hv[method] = float(np.mean(vals))
    pcm = d.loc["PCMAS"]
    rnd = d.loc["RandomFiltered"]
    nsga = d.loc["NSGA2"]
    pce = d.loc["PointCE"]
    bce = d.loc["BayesCE"]
    epcm = e.loc["PCMAS"]
    ernd = e.loc["RandomFiltered"]
    epce = e.loc["PointCE"]
    macros = {
        "RandomBayesD": rnd.bayes_d_error,
        "PointBayesD": pce.bayes_d_error,
        "BayesCEBayesD": bce.bayes_d_error,
        "NSGABayesD": nsga.bayes_d_error,
        "PCMASBayesD": pcm.bayes_d_error,
        "PCMASImbalance": pcm.imbalance,
        "NSGAImbalance": nsga.imbalance,
        "PointImbalance": pce.imbalance,
        "PCMASRMSE": epcm.avg_all_rmse_scaled,
        "RandomRMSE": ernd.avg_all_rmse_scaled,
        "PointRMSE": epce.avg_all_rmse_scaled,
        "PCMASRandomRMSEReduction": 100.0 * (ernd.avg_all_rmse_scaled - epcm.avg_all_rmse_scaled) / ernd.avg_all_rmse_scaled,
        "PCMASNSGAImbalanceReduction": 100.0 * (nsga.imbalance - pcm.imbalance) / nsga.imbalance,
        "PCMASPointImbalanceReduction": 100.0 * (pce.imbalance - pcm.imbalance) / pce.imbalance,
        "PCMASFinalHV": hv["PCMAS"],
        "NSGAFinalHV": hv["NSGA2"],
        "HVImprovement": 100.0 * (hv["PCMAS"] - hv["NSGA2"]) / hv["NSGA2"],
    }
    macro_lines = []
    for name, value in macros.items():
        digits = 1 if "Reduction" in name or "Improvement" in name else 4
        macro_lines.append(f"\\newcommand{{\\{name}}}{{{value:.{digits}f}}}")
    (pdir / "results_macros.tex").write_text("\n".join(macro_lines), encoding="utf-8")

    # Copy PDF figures into paper folder for a self-contained manuscript directory.
    ftarget = Path(paper_dir) / "figures"
    ftarget.mkdir(exist_ok=True)
    for f in (out / "figures").glob("*.pdf"):
        shutil.copy2(f, ftarget / f.name)
