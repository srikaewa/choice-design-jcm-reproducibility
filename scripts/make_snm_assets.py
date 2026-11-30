"""Generate every figure and LaTeX table of the manuscript from a results directory."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
res = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results_snm")
fig_dir = ROOT / "paper_jcm" / "figures"
tab_dir = ROOT / "paper_jcm" / "tables"
fig_dir.mkdir(parents=True, exist_ok=True)
tab_dir.mkdir(parents=True, exist_ok=True)

TITLE = {"a": "Scenario A: three-mode", "b": "Scenario B: four-mode", "c": "Scenario C: Swissmetro priors"}
LABEL = {"SNMMAS": "SNM-MAS", "PCMAS": "PC-MAS", "NSGA2": "NSGA-II", "MOEAD": "MOEA/D", "BayesCE": "Bayesian CE",
         "PointCE": "Point CE", "EWCE": "EW-CE", "BayesSA": "Bayesian SA", "RandomSearch": "Random Pareto",
         "RandomFeasible": "Random feasible", "SNM_NoPrice": "SNM no prices", "SNM_NoConflict": "SNM no conflict",
         "SNM_Shuffled": "SNM shuffled msgs", "SNM_ProbesOnly": "SNM probes only", "SNM_BoxScaled": "SNM box-scaled"}
MAIN = ["SNMMAS", "MOEAD", "NSGA2", "PCMAS", "BayesSA", "BayesCE", "PointCE", "EWCE", "RandomSearch"]
ABL = ["SNMMAS", "SNM_NoPrice", "SNM_NoConflict", "SNM_BoxScaled", "SNM_Shuffled", "SNM_ProbesOnly"]


def esc(s):
    return s.replace("_", r"\_")


for tag in (sys.argv[2] if len(sys.argv) > 2 else "ab"):
    d = res / tag if (res / tag).is_dir() else res
    q = pd.read_csv(d / "archive_quality.csv")
    summ = pd.read_csv(d / "summary.csv").set_index("method")
    comp = pd.read_csv(d / "comparisons.csv")

    # Table: summary
    rows = [r"\begin{tabular}{lrrrrr}", r"\toprule",
            r"Method & HV $\uparrow$ & IGD+ $\downarrow$ & RMSE $\downarrow$ & VOT err. $\downarrow$ & Time (s)\\", r"\midrule"]
    for m in MAIN + ["SNM_NoPrice", "SNM_NoConflict", "SNM_Shuffled", "SNM_ProbesOnly", "SNM_BoxScaled"]:
        r = summ.loc[m]
        rows.append(f"{LABEL[m]} & {r.hv:.3f} & {r.igd:.3f} & {r.rmse:.4f} & {r.vot_err:.4f} & {r.wall:.1f}\\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (tab_dir / f"summary_{tag}.tex").write_text("\n".join(rows))

    # Table: paired HV tests vs rivals
    h = comp[comp.metric == "hypervolume"].sort_values("family", ascending=False)
    rows = [r"\begin{tabular}{lrrrrr}", r"\toprule",
            r"SNM-MAS vs. & Mean diff. & 95\% CI & Wins/24 & Holm $p$\\", r"\midrule"]
    for _, r in h.iterrows():
        p = "$<0.001$" if r.holm_p < 0.001 else f"{r.holm_p:.3f}"
        rows.append(f"{LABEL[r.rival]} & {r.mean_advantage:+.3f} & [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] & {int(r.wins)} & {p}\\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (tab_dir / f"hv_tests_{tag}.tex").write_text("\n".join(rows).replace("rrrrr", "rrrr"))

    # Figure: hypervolume distribution
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    order = MAIN
    ax.boxplot([q[q.method == m].hypervolume for m in order], tick_labels=[LABEL[m] for m in order], showfliers=False)
    ax.set_ylabel("Fixed-reference hypervolume")
    ax.set_title(TITLE[tag])
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(fig_dir / f"hv_{tag}.pdf")
    plt.close(fig)

    # Figure: communication ablation
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    means = [q[q.method == m].hypervolume.mean() for m in ABL]
    sds = [q[q.method == m].hypervolume.std() / np.sqrt(24) for m in ABL]
    ax.bar([LABEL[m] for m in ABL], means, yerr=sds, color="#4C78A8")
    ax.set_ylabel("Hypervolume (mean $\\pm$ s.e.)")
    ax.set_title(TITLE[tag])
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(fig_dir / f"ablation_{tag}.pdf")
    plt.close(fig)

    # Figure: price trajectories (mean over seeds) of SNM-MAS
    traces = [pd.read_csv(p) for p in sorted(d.glob("trace_SNMMAS_*.csv"))]
    names = ["bayes_d", "tail_d", "difficulty", "level_imbalance", "correlation", "vot_se"]
    L = min(len(t) for t in traces)
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for n in names:
        ax.plot(np.mean([t[f"price_{n}"].to_numpy()[:L] for t in traces], axis=0), label=n)
    ax.set_xlabel("Negotiation round")
    ax.set_ylabel("Mean price")
    ax.set_title(TITLE[tag])
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / f"prices_{tag}.pdf")
    plt.close(fig)

    # Figure: Bayesian D-error vs VOT precision on the seed-3000 archives
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for m, c in [("SNMMAS", "C3"), ("MOEAD", "C0"), ("NSGA2", "C2"), ("PCMAS", "C1")]:
        f = sorted(d.glob(f"archive_{m}_*.csv"))[0]
        a = pd.read_csv(f)
        ax.scatter(a.test_bayes_d, a.test_vot_se, s=12, c=c, label=LABEL[m], alpha=0.8)
    ax.set_xlabel("Bayesian D-error")
    ax.set_ylabel("Relative VOT standard error")
    ax.set_title(TITLE[tag])
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / f"front_{tag}.pdf")
    plt.close(fig)

print("assets written to", fig_dir, tab_dir)
