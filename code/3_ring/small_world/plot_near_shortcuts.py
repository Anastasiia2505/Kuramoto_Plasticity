"""Figure for shortcuts that favour nearby oscillators, from results/3_ring/small_world/near_shortcuts.csv.gz:  python plot_near_shortcuts.py
Synchrony R and speeds by sign of K for fast axons, against the exponent "near" (0 = Watts-Strogatz)."""
import csv, gzip, json, os
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import numpy as np
import plot_small_world as B
import run_sweeps as S
from run_near_shortcuts import NEAR, OUT, P

by = defaultdict(list)
for d in csv.DictReader(gzip.open(OUT, "rt")):
    by[d["rule"], float(d["x"]), float(d["p"]), int(d["near"])].append(d)
num = lambda L, c: np.array([float(d[c]) for d in L if d[c]])
stats = []
for (r, x, p, a), L in sorted(by.items()):
    R = num(L, "R")
    stats.append(dict(rule=r, x=x, p=p, near=a, trials=len(L), R=round(float(np.median(R)), 3), R_above_half=int((R > .5).sum()),
                      states=dict(Counter(d["label"] for d in L).most_common()),
                      **{c: round(float(num(L, c).mean()), 3) for c in ("v_pos", "v_neg", "v_sc_pos", "v_sc_neg", "Kneg_sc", "tau_sc")}))
json.dump(stats, open(os.path.join(os.path.dirname(OUT), "near_shortcuts_stats.json"), "w"), indent=1)

COL = {"pairwise": "#2a78d6", "glial": "#eb6834", "updown": "#1a9a74"}
fig, ax = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True, layout="constrained")
for a, p in zip(ax, P):
    for r in B.RULES:
        L = [num(by[r, S.POINTS[r][2], p, q], "R") for q in NEAR]
        a.fill_between(NEAR, [np.percentile(q, 25) for q in L], [np.percentile(q, 75) for q in L], color=COL[r], alpha=.15, lw=0)
        a.plot(NEAR, [np.median(q) for q in L], "-o", color=COL[r], lw=2, label=f"{B.NAME[r]}, {B.PAR[r]} = {S.POINTS[r][2]:g}")
    a.set(title=f"p = {p:g}", xticks=NEAR, ylim=(0, 1), xlabel="preference for near targets, a\n(0 = standard small-world)")
    a.grid(axis="y", color="#e8e8e8", lw=.8)
ax[0].set_ylabel("global synchrony R")
ax[0].legend(frameon=False, fontsize=9.5, loc="upper left")
fig.suptitle("Synchrony when shortcuts favour nearby oscillators (fast axons, median and middle half of 50 trials)", fontsize=13)
B.save(fig, "near_shortcuts_sync")
