"""Worked example of one SNM-MAS negotiation round on real probes (scenario A, seed 5000)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from choice_design.algorithms import ObjectiveCache
from choice_design.messaging import PriceBoard, classify, post_messages, score
from choice_design.pareto import environmental_selection
from choice_design.snm_experiments import build_problem, load_scenario

cfg = load_scenario(ROOT / "config" / "default.yaml")
problem = build_problem(cfg)
s = cfg["snm"]
draws = problem.sample_prior_draws(10000 + 5000, n=problem.train_draw_count)
cache = ObjectiveCache(problem, draws, problem.theta_prior_mean, 10_000)
rng = np.random.default_rng(11)
pop = [problem.random_design(rng) for _ in range(40)]
vals = np.vstack([cache(d) for d in pop])
keep = environmental_selection(vals, 40)
av = vals[keep]
lo, hi = av.min(0), np.maximum(av.max(0), av.min(0) + 1e-6)
board = PriceBoard(6, s["price_step"], s["price_floor"])
for _ in range(10):
    board.update(av, lo, hi)
parent = pop[int(keep[0])]
pv = cache(parent)
probes = post_messages(problem, parent, pv, cache, list(range(6)), rng, int(s["cells_per_agent"]),
                       int(s["levels_per_cell"]), 30)
cons, cont = classify(probes, float(s["tolerance"]), lo, hi)
kind = {id(p): "consensual" for p in cons} | {id(p): "contested" for p in cont}
order = sorted(probes, key=lambda p: (0 if id(p) in {id(c) for c in cons} else 1 if id(p) in {id(c) for c in cont} else 2,
                                      -score(p, board.prices, lo, hi)))
D = np.array([(p.delta) / (hi - lo) for p in order])
names = ["Bayes D", "Tail D", "Difficulty", "Imbalance", "Correlation", "VOT s.e."]
alts = problem.alternatives
attrs = problem.attributes
rowlab = [f"task {p.cell[0]+1}, {alts[p.cell[1]]} {attrs[p.cell[2]]}" for p in order]

fig, ax = plt.subplots(figsize=(7.0, 4.4))
m = 0.35
im = ax.imshow(np.clip(D, -m, m), cmap="RdBu_r", vmin=-m, vmax=m, aspect="auto")
ax.set_xticks(range(6), names, rotation=30, ha="right")
ax.set_yticks(range(len(order)), rowlab, fontsize=7)
for i, p in enumerate(order):
    lab = kind.get(id(p), "no gain")
    ax.text(6.0, i, lab, va="center", fontsize=7, color={"consensual": "#1b6ca8", "contested": "#b35a00"}.get(lab, "0.4"))
    for j in range(6):
        ax.text(j, i, f"{D[i, j]:+.2f}", ha="center", va="center", fontsize=6)
ax.set_xlim(-0.5, 7.4)
ax.set_title("One negotiation round: normalized objective change of each probe\n(blue = improves, red = worsens; rows sorted by class, then price-weighted score)", fontsize=8)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.12)
cb.set_label("change / objective range (clipped)", fontsize=7)
fig.tight_layout()
out = ROOT / "paper_jcm" / "figures"
fig.savefig(out / "message_example.pdf")
print("prices", board.prices.round(3), "consensual", len(cons), "contested", len(cont), "probes", len(probes))
