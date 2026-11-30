"""Tables and figure for the tuned-rival validation block (results_rivals_tuned) and the tuning spread."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
res = ROOT / "results_rivals_tuned"
tab = ROOT / "paper_jcm" / "tables"
fig = ROOT / "paper_jcm" / "figures"
LAB = {"SNMMAS": "SNM-MAS", "MOEAD": "MOEA/D default", "MOEAD_Tuned": "MOEA/D tuned",
       "NSGA2": "NSGA-II default", "NSGA2_Tuned": "NSGA-II tuned"}
ORDER = ["MOEAD_Tuned", "SNMMAS", "MOEAD", "NSGA2_Tuned", "NSGA2"]
SC = {"a": "A", "b": "B", "c": "C"}

q = {t: pd.read_csv(res / f"quality_{t}.csv") for t in SC}
c = {t: pd.read_csv(res / f"comparisons_{t}.csv").set_index("rival") for t in SC}

rows = [r"\begin{tabular}{lrrr}", r"\toprule", "Method & A & B & C\\\\", r"\midrule"]
for m in ORDER:
    cells = [f"{q[t][q[t].method == m].hypervolume.mean():.3f} ({q[t][q[t].method == m].hypervolume.std():.3f})" for t in SC]
    rows.append(f"{LAB[m]} & " + " & ".join(cells) + "\\\\")
rows += [r"\bottomrule", r"\end{tabular}"]
(tab / "tuned_hv.tex").write_text("\n".join(rows))

rows = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
        r"SNM-MAS vs. & \multicolumn{2}{c}{A} & \multicolumn{2}{c}{B} & \multicolumn{2}{c}{C}\\",
        r"& diff. [95\% CI] & Holm $p$ & diff. [95\% CI] & Holm $p$ & diff. [95\% CI] & Holm $p$\\", r"\midrule"]
for r in ["MOEAD_Tuned", "MOEAD", "NSGA2_Tuned", "NSGA2"]:
    cells = []
    for t in SC:
        x = c[t].loc[r]
        p = "$<0.001$" if x.holm_p < 0.001 else f"{x.holm_p:.3f}"
        cells += [f"{x.mean_diff:+.3f} [{x.ci_lo:+.3f}, {x.ci_hi:+.3f}]", p]
    rows.append(f"{LAB[r]} & " + " & ".join(cells) + "\\\\")
rows += [r"\bottomrule", r"\end{tabular}"]
(tab / "tuned_tests.tex").write_text("\n".join(rows))

# tuning spread on the tuning seeds (A and B averaged)
d = pd.read_csv(ROOT / "results_pilot" / "tuning_rivals.csv")
tuned = json.loads((ROOT / "results_pilot" / "rivals_tuned.json").read_text())
DEFAULT = {"NSGA2": {"population_size": 40, "max_mutations": 3},
           "MOEAD": {"population_size": 40, "max_mutations": 3, "moead_neighborhood": 8}}
rows = [r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"Method & Configs & Worst & Median & Default & Best (chosen)\\", r"\midrule"]
spread = {}
for m in ("NSGA2", "MOEAD"):
    x = d[d.method == m]
    keys = list(DEFAULT[m])
    g = x.groupby(["scenario"] + keys).hv.mean().reset_index().groupby(keys).hv.mean()
    dflt = g.loc[tuple(DEFAULT[m][k] for k in keys)]
    spread[m] = (len(g), g.min(), g.median(), dflt, g.max())
    rows.append(f"{LAB[m].split()[0]} & {len(g)} & {g.min():.3f} & {g.median():.3f} & {dflt:.3f} & {g.max():.3f}\\\\")
rows += [r"\bottomrule", r"\end{tabular}"]
(tab / "tuning_spread.tex").write_text("\n".join(rows))
print(spread)

f, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=False)
for ax, t in zip(axs, SC):
    ax.boxplot([q[t][q[t].method == m].hypervolume for m in ORDER], tick_labels=[LAB[m] for m in ORDER], showfliers=False)
    ax.set_title(f"Scenario {SC[t]}", fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=6)
axs[0].set_ylabel("Fixed-reference hypervolume")
f.tight_layout()
f.savefig(fig / "hv_tuned.pdf")
