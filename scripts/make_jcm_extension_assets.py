"""Generate auditable JCM tables from frozen extension CSVs, not hand-edited numbers."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
res=ROOT/"results_jcm_revision"
tab=ROOT/"paper_jcm"/"tables"
methods=["MOEAD_6","MOEAD_5","SNM_Specialist","SNM_Identical","VOTCE"]
labels={"MOEAD_6":"MOEA/D, six objectives", "MOEAD_5":"MOEA/D, five objectives",
        "SNM_Specialist":"Objective-guided agents", "SNM_Identical":"Identical agents",
        "VOTCE":"Bayesian VOT coordinate exchange"}
scenarios=["a","b","c"]
q={s:pd.read_csv(res/f"quality_{s}.csv") for s in scenarios}
e={s:pd.read_csv(res/f"estimation_{s}.csv") for s in scenarios}
c={s:pd.read_csv(res/f"comparisons_{s}.csv") for s in scenarios}
assert all(d.seed.nunique()==24 and d.groupby("method").seed.nunique().eq(24).all() for d in q.values())
assert all(d.evaluations.eq(1200).all() for d in q.values())

def save(name,heading,rows):
    content="\n".join([r"\begin{tabular}{lrrr}",r"\toprule",heading,r"\midrule",*rows,r"\bottomrule",r"\end{tabular}"])
    (tab/name).write_text(content+"\n")

rows=[]
for m in methods:
    cells=[f"{q[s].loc[q[s].method.eq(m),'hypervolume'].mean():.3f}" for s in scenarios]
    rows.append(labels[m]+" & "+" & ".join(cells)+r"\\")
save("jcm_extension_hv.tex",r"Method & A & B & C\\",rows)

rows=[]
for m in methods:
    cells=[f"{q[s].loc[q[s].method.eq(m),'vot_rse'].mean():.3f}" for s in scenarios]
    rows.append(labels[m]+" & "+" & ".join(cells)+r"\\")
save("jcm_extension_vot_precision.tex",r"Method & A & B & C\\",rows)

rows=[]
for m in methods:
    cells=[f"{e[s].loc[e[s].method.eq(m),'signed_vot_log_error'].mean():.4f}" for s in scenarios]
    rows.append(labels[m]+" & "+" & ".join(cells)+r"\\")
save("jcm_extension_vot_error.tex",r"Method & A & B & C\\",rows)

rows=[]
for metric in ["SNM_Specialist - SNM_Identical","SNM_Specialist - MOEAD_6","MOEAD_6 - MOEAD_5"]:
    cells=[]
    for s in scenarios:
        r=c[s].set_index("comparison").loc[metric]
        cells.append(f"{r.mean_hv_delta:+.3f}")
    rows.append(metric.replace("_",r"\_")+" & "+" & ".join(cells)+r"\\")
save("jcm_extension_hv_diffs.tex",r"Paired comparison & A & B & C\\",rows)

sign_counts={s:int(e[s].vot_sign_reversed.sum()) for s in scenarios}
all_converged={s:bool(e[s].converged.all()) for s in scenarios}

# Numerical-stability diagnostics: recompute cap activation on independently held-out
# parameter draws for every selected archive compromise, including VOT-CE.
from choice_design.snm_experiments import build_problem, load_scenario
cap_rows=[]
for tag in scenarios:
    filename={"a":"default.yaml","b":"scenario_b.yaml","c":"scenario_c.yaml"}[tag]
    problem=build_problem(load_scenario(ROOT/"config"/filename))
    for s in sorted(q[tag].seed.unique()):
        draws=problem.sample_prior_draws(20000+int(s),n=problem.test_draw_count)
        for m in methods:
            d=np.load(res/f"{tag}_{s}_{m}.npz")["design"]
            rate=float(np.mean(problem.vot_relative_ses(d,draws)>=10.0))
            cap_rows.append({"scenario":tag,"seed":s,"method":m,"cap_fraction":rate})
cap=pd.DataFrame(cap_rows)
cap.to_csv(res/"vot_cap_diagnostics.csv",index=False)
print("Mean hypervolume:\n",pd.concat(q).groupby(["scenario","method"]).hypervolume.mean().round(4).to_string())
print("Mean external VOT RSE:\n",pd.concat(q).groupby(["scenario","method"]).vot_rse.mean().round(4).to_string())
print("Mean empirical signed VOT log error:\n",pd.concat(e).groupby(["scenario","method"]).signed_vot_log_error.mean().round(5).to_string())
print("Sign reversal counts:",sign_counts,"Convergence:",all_converged)
print("Cap rates:",cap.groupby(["scenario","method"]).cap_fraction.mean().round(5).to_string())
