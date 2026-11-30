from __future__ import annotations

from pathlib import Path
import json
import math
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results_strengthened"
TABLES = RESULTS / "tables"
TRACES = RESULTS / "traces"
ARCHIVES = RESULTS / "archives"
DESIGNS = RESULTS / "designs"
PAPER = ROOT / "paper"
FIGDIR = PAPER / "figures_strengthened"
TEXDIR = PAPER / "generated_tables_strengthened"
FIGDIR.mkdir(parents=True, exist_ok=True)
TEXDIR.mkdir(parents=True, exist_ok=True)

METHOD_ORDER = [
    "RandomFeasible", "RandomSearch", "PointCE", "BayesCE", "EWCE",
    "BayesSA", "NSGA2", "MOEAD", "PCMAS",
]
DISPLAY = {
    "RandomFeasible": "Random feasible",
    "RandomSearch": "Random search",
    "PointCE": "Point CE",
    "BayesCE": "Bayesian CE",
    "EWCE": "EW CE",
    "BayesSA": "Bayesian SA",
    "NSGA2": "NSGA-II",
    "MOEAD": "MOEA/D",
    "PCMAS": "PC-MAS",
    "Full_PCMAS": "Full PC-MAS",
    "Equal_Budgets": "Equal budgets",
    "No_Explorer": "No explorer",
    "Reject_Only": "Reject only",
    "Generic_Pareto_Search": "Generic Pareto search",
}


def esc(s: object) -> str:
    text = str(s)
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    }
    for a, b in replacements.items():
        text = text.replace(a, b)
    return text


def fmt(v: object, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    if isinstance(v, (np.integer, int)):
        return str(int(v))
    try:
        x = float(v)
    except Exception:
        return esc(v)
    if abs(x) >= 100:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:.2f}"
    if abs(x) >= 1:
        return f"{x:.3f}"
    if x == 0:
        return "0"
    if abs(x) < 1e-3:
        return f"{x:.2e}"
    return f"{x:.{digits}f}"


def pm(mean: float, sd: float, digits: int = 4) -> str:
    return f"{fmt(mean, digits)} $\\pm$ {fmt(sd, digits)}"


def write_tabular(filename: str, headers: list[str], rows: list[list[object]], align: str | None = None,
                  longtable: bool = False, caption: str | None = None, label: str | None = None) -> None:
    n = len(headers)
    if align is None:
        align = "l" + "r" * (n - 1)
    env = "longtable" if longtable else "tabular"
    lines: list[str] = []
    if not longtable:
        lines.append(r"\begin{table}[!htbp]")
        lines.append(r"\centering")
        lines.append(r"\small")
        lines.append(r"\setlength{\tabcolsep}{4pt}")
        if n >= 6:
            lines.append(r"\resizebox{\textwidth}{!}{%")
        lines.append(rf"\begin{{{env}}}{{{align}}}")
    else:
        lines.append(r"\small")
        lines.append(r"\setlength{\tabcolsep}{3pt}")
        lines.append(rf"\begin{{{env}}}{{{align}}}")
        if caption:
            lines.append(rf"\caption{{{caption}}}" + (rf"\label{{{label}}}" if label else "") + r"\\")
    lines.append(r"\toprule")
    lines.append(" & ".join(headers) + r" \\")
    lines.append(r"\midrule")
    if longtable:
        lines.append(r"\endfirsthead")
        lines.append(r"\toprule")
        lines.append(" & ".join(headers) + r" \\")
        lines.append(r"\midrule")
        lines.append(r"\endhead")
    for row in rows:
        lines.append(" & ".join(str(x) for x in row) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(rf"\end{{{env}}}")
    if not longtable and n >= 6:
        lines.append(r"}%")
    if not longtable:
        if caption:
            lines.append(rf"\caption{{{caption}}}")
        if label:
            lines.append(rf"\label{{{label}}}")
        lines.append(r"\end{table}")
    (TEXDIR / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def ordered(df: pd.DataFrame, key: str = "method") -> pd.DataFrame:
    rank = {m: i for i, m in enumerate(METHOD_ORDER)}
    return df.assign(_rank=df[key].map(rank).fillna(999)).sort_values("_rank").drop(columns="_rank")


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGDIR / f"{name}.pdf", bbox_inches="tight")
    plt.savefig(FIGDIR / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close()


def main_tables() -> dict[str, float]:
    d = ordered(pd.read_csv(TABLES / "main_design_summary.csv"))
    a = ordered(pd.read_csv(TABLES / "main_archive_quality_summary.csv"))
    e = ordered(pd.read_csv(TABLES / "main_estimation_summary.csv"))
    merged = d.merge(a, on="method").merge(e, on="method")

    rows = []
    for _, r in merged.iterrows():
        rows.append([
            esc(DISPLAY[r.method]),
            pm(r.test_bayes_d_mean, r.test_bayes_d_std),
            pm(r.test_tail_d_mean, r.test_tail_d_std),
            pm(r.difficulty_mean, r.difficulty_std),
            pm(r.level_imbalance_mean, r.level_imbalance_std),
            pm(r.correlation_mean, r.correlation_std),
        ])
    write_tabular(
        "main_design_table.tex",
        ["Method", "$f_1$", "$f_2$", "$f_3$", "$f_4$", "$f_5$"], rows,
        align="lccccc",
        caption="Out-of-sample selected-design objectives over eight paired search seeds (mean $\\pm$ standard deviation). Lower is preferred for all objectives.",
        label="tab:main_design",
    )

    rows = []
    for _, r in merged.iterrows():
        rows.append([
            esc(DISPLAY[r.method]), fmt(r.max_abs_correlation_mean),
            fmt(r.correlation_min_eigenvalue_mean), fmt(r.correlation_condition_number_mean),
            fmt(r.correlation_constant_columns_mean, 0),
        ])
    write_tabular(
        "correlation_diagnostics_table.tex",
        ["Method", "Max. $|\\rho|$", "Min. eigenvalue", "Condition no.", "Constant cols."], rows,
        align="lrrrr",
        caption="External correlation diagnostics for selected designs. Constant decoded design columns are excluded before forming the correlation matrix; lower maximum correlation and condition number, and higher minimum eigenvalue, indicate less severe dependence.",
        label="tab:correlation_diagnostics",
    )

    rows = []
    for _, r in merged.iterrows():
        rows.append([
            esc(DISPLAY[r.method]),
            pm(r.test_hypervolume_mean, r.test_hypervolume_std),
            pm(r.test_igd_plus_mean, r.test_igd_plus_std),
            pm(r.test_additive_epsilon_mean, r.test_additive_epsilon_std),
            fmt(r.archive_size_mean_y, 2),
            fmt(r.train_hv_auc_mean, 4),
        ])
    write_tabular(
        "archive_quality_table.tex",
        ["Method", "HV $\\uparrow$", "IGD$^+$ $\\downarrow$", "$\\epsilon^+$ $\\downarrow$", "Archive", "HV-AUC $\\uparrow$"], rows,
        align="lccccc",
        caption="Out-of-sample archive quality. Hypervolume uses one fixed, prespecified five-dimensional reference box; IGD$^+$ and additive $\\epsilon$ use the pooled non-dominated set within each seed.",
        label="tab:archive_quality",
    )

    rows = []
    for _, r in merged.iterrows():
        rows.append([
            esc(DISPLAY[r.method]), fmt(r.rmse_all_scaled, 5), fmt(r.rmse_time, 5),
            fmt(r.rmse_cost, 5), fmt(r.rmse_reliability, 5),
            fmt(r.rmse_asc_bus, 5), fmt(r.rmse_asc_rail, 5), fmt(r.convergence_rate, 3),
        ])
    write_tabular(
        "estimation_table.tex",
        ["Method", "All scaled", "Time", "Cost", "Reliab.", "ASC bus", "ASC rail", "Conv."], rows,
        align="lrrrrrrr",
        caption="Parameter-recovery RMSE from 40 paired Monte Carlo data sets per method (eight designs by five response replications; 600 respondents). Generic slopes are shown in original units; the all-parameter measure uses the scaled estimable vector.",
        label="tab:estimation",
    )

    rows = []
    for _, r in merged.iterrows():
        rows.append([
            esc(DISPLAY[r.method]), fmt(r.evaluations_mean, 0), pm(r.wall_seconds_mean, r.wall_seconds_std, 3),
            fmt(r.archive_size_mean_x, 2), "No" if r.method == "RandomFeasible" else "Yes",
        ])
    write_tabular(
        "computational_table.tex",
        ["Method", "Evaluations", "Wall time (s)", "Archive", "Budget matched"], rows,
        align="lrrrr",
        caption="Computational effort on the common implementation. Every search method except the one-shot random feasible reference evaluates exactly 1,200 unique candidate designs under its declared scalar or vector criterion.",
        label="tab:computational",
    )

    return {row.method: float(row.rmse_all_scaled) for _, row in merged.iterrows()}


def sensitivity_tables() -> None:
    ab = pd.read_csv(TABLES / "ablation_runs.csv")
    ab_sum = ab.groupby("variant", sort=False).agg(
        hv_mean=("hypervolume", "mean"), hv_sd=("hypervolume", "std"),
        igd_mean=("igd_plus", "mean"), igd_sd=("igd_plus", "std"),
        auc_mean=("hv_auc", "mean"), auc_sd=("hv_auc", "std"),
        bayes_mean=("test_bayes_d", "mean"), tail_mean=("test_tail_d", "mean"),
        seconds=("wall_seconds", "mean"),
    ).reset_index()
    rows = []
    for _, r in ab_sum.iterrows():
        rows.append([
            esc(DISPLAY[r.variant]), pm(r.hv_mean, r.hv_sd), pm(r.igd_mean, r.igd_sd),
            pm(r.auc_mean, r.auc_sd), fmt(r.bayes_mean), fmt(r.tail_mean), fmt(r.seconds, 3),
        ])
    write_tabular(
        "ablation_table.tex",
        ["Variant", "HV $\\uparrow$", "IGD$^+$ $\\downarrow$", "HV-AUC $\\uparrow$", "$f_1$", "$f_2$", "Seconds"], rows,
        align="lcccccc",
        caption="PC-MAS ablation over six paired seeds. The generic control uses the same archive, evaluation budget, mutation, and repair space but no objective-specialist allocation.",
        label="tab:ablation",
    )

    pr = pd.read_csv(TABLES / "prior_draw_sensitivity_runs.csv")
    ps = pr.groupby("train_draws").agg(
        bayes_mean=("test_bayes_d", "mean"), bayes_sd=("test_bayes_d", "std"),
        tail_mean=("test_tail_d", "mean"), tail_sd=("test_tail_d", "std"),
        q90_mean=("test_q90_d", "mean"), q90_sd=("test_q90_d", "std"),
        hv_mean=("hypervolume", "mean"), hv_sd=("hypervolume", "std"),
        seconds=("wall_seconds", "mean"),
    ).reset_index()
    rows = [[fmt(r.train_draws, 0), pm(r.bayes_mean, r.bayes_sd), pm(r.tail_mean, r.tail_sd),
             pm(r.q90_mean, r.q90_sd), pm(r.hv_mean, r.hv_sd), fmt(r.seconds, 3)] for _, r in ps.iterrows()]
    write_tabular(
        "prior_draw_table.tex",
        ["Training draws", "$f_1^{test}$", "$f_2^{test}$", "$Q_{0.90}^{test}$", "HV", "Seconds"], rows,
        align="rccccc",
        caption="Sensitivity to the number of Sobol prior draws used during PC-MAS optimization. Every result is independently evaluated with 1,024 test draws.",
        label="tab:prior_draws",
    )

    ds = pd.read_csv(TABLES / "difficulty_sensitivity_runs.csv")
    dg = ds.groupby("variant", sort=False).agg(
        bayes=("test_bayes_d", "mean"), tail=("test_tail_d", "mean"),
        difficulty=("difficulty", "mean"), level=("level_imbalance", "mean"),
        corr=("correlation", "mean"), hv=("hypervolume", "mean"),
        entropy_lower=("entropy_lower", "first"), entropy_upper=("entropy_upper", "first"),
        pmax_lower=("pmax_lower", "first"), pmax_upper=("pmax_upper", "first"), gap=("gap_upper", "first"),
    ).reset_index()
    rows = []
    for _, r in dg.iterrows():
        rows.append([
            esc(r.variant.replace("_", " ").title()),
            f"[{r.entropy_lower:.2f},{r.entropy_upper:.2f}]",
            f"[{r.pmax_lower:.2f},{r.pmax_upper:.2f}]",
            fmt(r.gap, 2), fmt(r.difficulty), fmt(r.bayes), fmt(r["tail"]), fmt(r.hv),
        ])
    write_tabular(
        "difficulty_sensitivity_table.tex",
        ["Setting", "Entropy band", "$p_{max}$ band", "Gap cap", "$f_3$", "$f_1$", "$f_2$", "HV"], rows,
        align="lccccccc",
        caption="Sensitivity of the predicted task-difficulty proxy to its acceptable bands. The proxy is not interpreted as observed respondent burden.",
        label="tab:difficulty_sensitivity",
    )

    sc = pd.read_csv(TABLES / "scaling_summary.csv")
    rows = []
    for _, r in sc.iterrows():
        rows.append([
            esc(r.scenario.title()), esc(DISPLAY[r.method]), fmt(r.decision_cells, 0), fmt(r.parameters, 0),
            fmt(r.test_bayes_d), fmt(r.test_tail_d), fmt(r.igd_plus), fmt(r.wall_seconds, 3),
        ])
    write_tabular(
        "scaling_table.tex",
        ["Scenario", "Method", "Cells", "Params.", "$f_1^{test}$", "$f_2^{test}$", "IGD$^+$", "Seconds"], rows,
        align="llrrrrrr",
        caption="Scaling experiment at the same 1,200-evaluation budget. The small case has 108 decision cells and five parameters; the medium case has 256 cells and seven parameters.",
        label="tab:scaling",
    )

    ht = ordered(pd.read_csv(TABLES / "heterogeneity_summary.csv"))
    rows = [[esc(DISPLAY[r.method]), fmt(r.known_class_parameter_rmse_scaled, 5),
             fmt(r.segment_a_converged, 3), fmt(r.segment_b_converged, 3)] for _, r in ht.iterrows()]
    write_tabular(
        "heterogeneity_table.tex",
        ["Method", "Known-class RMSE", "Conv. A", "Conv. B"], rows,
        align="lrrr",
        caption="Two-segment heterogeneity stress test with known class membership. This is not a mixed-logit estimation experiment; it tests recovery under two distinct coefficient vectors.",
        label="tab:heterogeneity",
    )

    pb = pd.read_csv(TABLES / "paired_bootstrap_differences.csv")
    rows = []
    for _, r in pb.iterrows():
        rows.append([esc(r.comparison.replace("PCMAS", "PC-MAS")), fmt(r.mean_paired_ASE_difference, 7),
                     f"[{fmt(r['ci_2.5'], 7)}, {fmt(r['ci_97.5'], 7)}]"])
    write_tabular(
        "paired_bootstrap_table.tex",
        ["Comparison", "Mean ASE difference", "95\\% paired bootstrap CI"], rows,
        align="lrr",
        caption="Cluster paired-bootstrap differences in average squared error of the scaled parameter vector. The eight search seeds are resampled with replacement; all five paired response replications are retained within each selected seed. Positive values indicate larger error for PC-MAS.",
        label="tab:bootstrap",
    )

    stress = pd.read_csv(TABLES / "prior_distribution_stress_summary.csv")
    chosen = ["BayesCE", "EWCE", "BayesSA", "NSGA2", "MOEAD", "PCMAS"]
    rows = []
    for dist in ["normal", "diffuse", "correlated", "mixture", "shifted"]:
        row = [esc(dist.title())]
        for m in chosen:
            x = stress[(stress.test_distribution == dist) & (stress.method == m)].iloc[0]
            row.append(fmt(x.test_tail_d))
        rows.append(row)
    write_tabular(
        "prior_stress_table.tex",
        ["Test prior"] + [esc(DISPLAY[m]) for m in chosen], rows,
        align="l" + "r" * len(chosen),
        caption="Out-of-distribution tail D-error under five independently generated prior test distributions. Lower values are preferred.",
        label="tab:prior_stress",
    )


def appendices() -> None:
    runs = ordered(pd.read_csv(TABLES / "main_design_runs.csv"))
    rows = []
    for _, r in runs.sort_values(["search_seed", "_rank"] if "_rank" in runs.columns else ["search_seed", "method"]).iterrows():
        rows.append([
            fmt(r.search_seed, 0), esc(DISPLAY[r.method]), fmt(r.test_bayes_d), fmt(r.test_tail_d),
            fmt(r.test_q90_d), fmt(r.difficulty), fmt(r.level_imbalance), fmt(r.correlation),
            fmt(r.wall_seconds, 3), fmt(r.archive_size, 0),
        ])
    write_tabular(
        "seed_design_longtable.tex",
        ["Seed", "Method", "$f_1$", "$f_2$", "$Q_{.90}$", "$f_3$", "$f_4$", "$f_5$", "s", "Archive"], rows,
        align="rllrrrrrrr", longtable=True,
        caption="Complete seed-level selected-design results.", label="tab:seed_design",
    )

    est = pd.read_csv(TABLES / "main_estimation_runs.csv")
    rows = []
    for _, r in est.sort_values(["search_seed", "response_rep", "method"]).iterrows():
        rows.append([
            fmt(r.search_seed, 0), fmt(r.response_rep, 0), esc(DISPLAY[r.method]),
            fmt(math.sqrt(r.ase_scaled), 5), "1" if bool(r.converged) else "0", fmt(r.iterations, 0),
        ])
    write_tabular(
        "estimation_runs_longtable.tex",
        ["Search seed", "Response rep.", "Method", "Scaled RMSE", "Conv.", "Iter."], rows,
        align="rrlrrr", longtable=True,
        caption="Complete paired parameter-estimation run diagnostics.", label="tab:est_runs",
    )

    for method in METHOD_ORDER:
        path = DESIGNS / f"{method}_selected.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        attr_cols = [c for c in df.columns if c not in {"task", "alternative"}]
        rows = []
        for _, r in df.iterrows():
            rows.append([fmt(r.task, 0), esc(r.alternative)] + [fmt(r[c], 1) for c in attr_cols])
        write_tabular(
            f"selected_design_{method}.tex",
            ["Task", "Alternative"] + [esc(c.replace("_", " ").title()) for c in attr_cols], rows,
            align="rl" + "r" * len(attr_cols), longtable=True,
            caption=f"Complete representative selected design for {DISPLAY[method]}.",
            label=f"tab:design_{method.lower()}",
        )

    for method in ["NSGA2", "MOEAD", "PCMAS", "RandomSearch"]:
        path = ARCHIVES / f"{method}_external_archive_seed0.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        rows = []
        for i, r in df.iterrows():
            rows.append([fmt(i + 1, 0), fmt(r.test_bayes_d), fmt(r.test_tail_d), fmt(r.difficulty),
                         fmt(r.level_imbalance), fmt(r.correlation)])
        write_tabular(
            f"archive_{method}_longtable.tex",
            ["No.", "$f_1$", "$f_2$", "$f_3$", "$f_4$", "$f_5$"], rows,
            align="rrrrrr", longtable=True,
            caption=f"Representative seed-0 out-of-sample non-dominated archive for {DISPLAY[method]}.",
            label=f"tab:archive_{method.lower()}",
        )


def figures() -> None:
    d = ordered(pd.read_csv(TABLES / "main_design_summary.csv"))
    a = ordered(pd.read_csv(TABLES / "main_archive_quality_summary.csv"))
    e = ordered(pd.read_csv(TABLES / "main_estimation_summary.csv"))
    labels = [DISPLAY[m] for m in d.method]
    x = np.arange(len(labels))

    plt.figure(figsize=(10.2, 5.0))
    w = 0.38
    plt.bar(x - w/2, d.test_bayes_d_mean, w, yerr=d.test_bayes_d_std, capsize=3, label="Bayesian D-error")
    plt.bar(x + w/2, d.test_tail_d_mean, w, yerr=d.test_tail_d_std, capsize=3, label="Tail D-error")
    plt.ylabel("Out-of-sample D-error")
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.legend()
    savefig("main_robustness")

    plt.figure(figsize=(10.2, 4.8))
    plt.bar(np.arange(len(a)), a.test_hypervolume_mean, yerr=a.test_hypervolume_std, capsize=3)
    plt.ylabel("Fixed-reference hypervolume")
    plt.xticks(np.arange(len(a)), [DISPLAY[m] for m in a.method], rotation=30, ha="right")
    savefig("main_hypervolume")

    plt.figure(figsize=(10.2, 4.8))
    plt.bar(np.arange(len(e)), e.rmse_all_scaled)
    plt.ylabel("Scaled parameter RMSE")
    plt.xticks(np.arange(len(e)), [DISPLAY[m] for m in e.method], rotation=30, ha="right")
    savefig("estimation_rmse_strengthened")

    plt.figure(figsize=(10.2, 4.8))
    plt.bar(np.arange(len(d)), d.wall_seconds_mean, yerr=d.wall_seconds_std, capsize=3)
    plt.ylabel("Wall time per search (s)")
    plt.xticks(np.arange(len(d)), labels, rotation=30, ha="right")
    savefig("runtime_strengthened")

    # Anytime curves interpolated at common evaluation checkpoints.
    checkpoints = np.arange(40, 1201, 40)
    plt.figure(figsize=(9.0, 5.2))
    for method in ["RandomSearch", "NSGA2", "MOEAD", "PCMAS"]:
        curves = []
        for seed in range(8):
            path = TRACES / f"{method}_seed{seed}.csv"
            tr = pd.read_csv(path)
            xx = tr.evaluations.to_numpy(float)
            yy = tr.hypervolume.to_numpy(float)
            order = np.argsort(xx)
            curves.append(np.interp(checkpoints, xx[order], yy[order], left=yy[order][0], right=yy[order][-1]))
        arr = np.vstack(curves)
        plt.plot(checkpoints, arr.mean(axis=0), label=DISPLAY[method])
        plt.fill_between(checkpoints, arr.mean(axis=0)-arr.std(axis=0), arr.mean(axis=0)+arr.std(axis=0), alpha=0.15)
    plt.xlabel("Unique candidate-design evaluations")
    plt.ylabel("Training hypervolume")
    plt.legend()
    savefig("anytime_hypervolume")

    ab = pd.read_csv(TABLES / "ablation_runs.csv")
    ag = ab.groupby("variant", sort=False).agg(mean=("hypervolume", "mean"), sd=("hypervolume", "std")).reset_index()
    plt.figure(figsize=(8.8, 4.8))
    plt.bar(np.arange(len(ag)), ag["mean"], yerr=ag.sd, capsize=3)
    plt.ylabel("Out-of-sample hypervolume")
    plt.xticks(np.arange(len(ag)), [DISPLAY[v] for v in ag.variant], rotation=25, ha="right")
    savefig("ablation_hypervolume")

    pr = pd.read_csv(TABLES / "prior_draw_sensitivity_runs.csv")
    pg = pr.groupby("train_draws").agg(tail=("test_tail_d", "mean"), tail_sd=("test_tail_d", "std"),
                                            hv=("hypervolume", "mean"), hv_sd=("hypervolume", "std")).reset_index()
    plt.figure(figsize=(7.8, 4.8))
    plt.errorbar(pg["train_draws"], pg["tail"], yerr=pg["tail_sd"], marker="o", capsize=3)
    plt.xlabel("Sobol prior draws used in optimization")
    plt.ylabel("Independent-test tail D-error")
    plt.xscale("log", base=2)
    plt.xticks(pg.train_draws, [str(int(x)) for x in pg.train_draws])
    savefig("prior_draw_tail_sensitivity")

    ds = pd.read_csv(TABLES / "difficulty_sensitivity_runs.csv")
    dg = ds.groupby("variant", sort=False).agg(hv=("hypervolume", "mean"), sd=("hypervolume", "std")).reset_index()
    plt.figure(figsize=(8.2, 4.6))
    plt.bar(np.arange(len(dg)), dg.hv, yerr=dg.sd, capsize=3)
    plt.ylabel("Out-of-sample hypervolume")
    plt.xticks(np.arange(len(dg)), [v.replace("_", " ").title() for v in dg.variant], rotation=20, ha="right")
    savefig("difficulty_threshold_sensitivity")

    stress = pd.read_csv(TABLES / "prior_distribution_stress_summary.csv")
    plt.figure(figsize=(9.4, 5.2))
    distributions = ["normal", "diffuse", "correlated", "mixture", "shifted"]
    for method in ["BayesCE", "EWCE", "BayesSA", "NSGA2", "MOEAD", "PCMAS"]:
        ss = stress[stress.method == method].set_index("test_distribution").loc[distributions]
        plt.plot(np.arange(len(distributions)), ss.test_tail_d, marker="o", label=DISPLAY[method])
    plt.ylabel("Tail D-error")
    plt.xticks(np.arange(len(distributions)), [d.title() for d in distributions])
    plt.legend(ncol=2)
    savefig("prior_distribution_stress")

    sc = pd.read_csv(TABLES / "scaling_summary.csv")
    plt.figure(figsize=(8.6, 4.8))
    positions = np.arange(4)
    width = 0.36
    methods = ["RandomSearch", "NSGA2", "MOEAD", "PCMAS"]
    for i, scenario in enumerate(["small", "medium"]):
        vals = sc[sc.scenario == scenario].set_index("method").loc[methods].igd_plus.to_numpy()
        plt.bar(positions + (i - 0.5) * width, vals, width, label=scenario.title())
    plt.ylabel("Scenario-specific IGD$^+$")
    plt.xticks(positions, [DISPLAY[m] for m in methods], rotation=15, ha="right")
    plt.legend()
    savefig("scaling_igd")

    ht = ordered(pd.read_csv(TABLES / "heterogeneity_summary.csv"))
    plt.figure(figsize=(10.0, 4.8))
    plt.bar(np.arange(len(ht)), ht.known_class_parameter_rmse_scaled)
    plt.ylabel("Known-class scaled parameter RMSE")
    plt.xticks(np.arange(len(ht)), [DISPLAY[m] for m in ht.method], rotation=30, ha="right")
    savefig("heterogeneity_rmse")

    # Representative Pareto projection.
    plt.figure(figsize=(8.0, 5.4))
    markers = {"RandomSearch": "x", "NSGA2": "o", "MOEAD": "s", "PCMAS": "^"}
    for method in markers:
        ar = pd.read_csv(ARCHIVES / f"{method}_external_archive_seed0.csv")
        plt.scatter(ar.test_bayes_d, ar.level_imbalance, marker=markers[method], label=DISPLAY[method], alpha=0.75)
    plt.xlabel("Out-of-sample Bayesian D-error")
    plt.ylabel("Level imbalance")
    plt.legend()
    savefig("pareto_projection_strengthened")

    tr = pd.read_csv(TRACES / "PCMAS_seed0.csv")
    alloc_cols = [c for c in tr.columns if c.startswith("alloc_")]
    plt.figure(figsize=(9.4, 5.0))
    for c in alloc_cols:
        plt.plot(tr.generation, tr[c], marker=".", label=c.replace("alloc_", "").replace("_", " ").title())
    plt.xlabel("Generation")
    plt.ylabel("Proposal allocation")
    plt.legend(ncol=2)
    savefig("pcmas_agent_allocation")

    prop_cols = [c for c in tr.columns if c.startswith("proposals_")]
    success_cols = [c for c in tr.columns if c.startswith("success_")]
    rates = []
    names = []
    for pc, sc_col in zip(prop_cols, success_cols):
        rates.append(float(tr[sc_col].iloc[-1] / max(tr[pc].iloc[-1], 1)))
        names.append(pc.replace("proposals_", "").replace("_", " ").title())
    plt.figure(figsize=(8.6, 4.6))
    plt.bar(np.arange(len(rates)), rates)
    plt.ylabel("Archive-survival credit rate")
    plt.xticks(np.arange(len(rates)), names, rotation=25, ha="right")
    savefig("pcmas_agent_credit")


def macros() -> None:
    d = pd.read_csv(TABLES / "main_design_summary.csv").set_index("method")
    a = pd.read_csv(TABLES / "main_archive_quality_summary.csv").set_index("method")
    e = pd.read_csv(TABLES / "main_estimation_summary.csv").set_index("method")
    ab = pd.read_csv(TABLES / "ablation_runs.csv").groupby("variant").mean(numeric_only=True)
    lines = [
        rf"\newcommand{{\TrainPriorDraws}}{{64}}",
        rf"\newcommand{{\TestPriorDraws}}{{1024}}",
        rf"\newcommand{{\EvalBudget}}{{1,200}}",
        rf"\newcommand{{\SearchSeeds}}{{8}}",
        rf"\newcommand{{\ResponseRuns}}{{40}}",
        rf"\newcommand{{\PCBayesD}}{{{d.loc['PCMAS','test_bayes_d_mean']:.4f}}}",
        rf"\newcommand{{\PCTailD}}{{{d.loc['PCMAS','test_tail_d_mean']:.4f}}}",
        rf"\newcommand{{\PCHV}}{{{a.loc['PCMAS','test_hypervolume_mean']:.3f}}}",
        rf"\newcommand{{\MOEADHV}}{{{a.loc['MOEAD','test_hypervolume_mean']:.3f}}}",
        rf"\newcommand{{\NSGAHV}}{{{a.loc['NSGA2','test_hypervolume_mean']:.3f}}}",
        rf"\newcommand{{\PCRmse}}{{{e.loc['PCMAS','rmse_all_scaled']:.4f}}}",
        rf"\newcommand{{\EWCRmse}}{{{e.loc['EWCE','rmse_all_scaled']:.4f}}}",
        rf"\newcommand{{\GenericHV}}{{{ab.loc['Generic_Pareto_Search','hypervolume']:.3f}}}",
        rf"\newcommand{{\FullHV}}{{{ab.loc['Full_PCMAS','hypervolume']:.3f}}}",
    ]
    (TEXDIR / "results_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def revision_summary() -> None:
    payload = {
        "title_retained": "A Multi-Agent AI Framework for Robust Multi-Objective Transportation Choice Experimental Designs",
        "training_prior_draws": 64,
        "independent_test_draws": 1024,
        "evaluation_budget": 1200,
        "objectives": ["Bayesian D-error", "tail log-D-error", "predicted task difficulty", "level imbalance", "correlation"],
        "methods": METHOD_ORDER,
        "experiments": ["matched-budget benchmark", "ablation", "prior-draw sensitivity", "difficulty sensitivity", "prior-distribution stress", "scaling", "known-class heterogeneity"],
    }
    (RESULTS / "paper_asset_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main_tables()
    sensitivity_tables()
    appendices()
    figures()
    macros()
    revision_summary()
    print(f"Wrote figures to {FIGDIR}")
    print(f"Wrote LaTeX tables to {TEXDIR}")
