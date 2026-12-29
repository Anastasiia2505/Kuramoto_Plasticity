"""figures/ from summary_small_world.json and summary_modular.json"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.normpath(os.path.join(HERE, "..", "..", "..", "results", "3_ring", "recall_sparse"))
FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
# project colours; every rule also has its own marker
ST = {"fixed": ("#666666", "s", "No speed plasticity, v = 0.14"), "fixed_fast": ("#b0b0b0", "D", "No speed plasticity, v = 0.5"),
      "pairwise": ("#257de0", "o", "Pairwise (per axon)"), "glial_s": ("#f47230", "^", "Glial, signal scaled (per neuron)"),
      "updown": ("#00b894", "v", "Up/down (per neuron)")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8e8e8", "axes.axisbelow": True})

def panel(ax, x, get, lab=False, width=.13):
    for i, (c, (col, mk, name)) in enumerate(ST.items()):
        y = np.array([get(q, c) for q in x], float); xs = np.arange(len(x)) + (i - 2) * width
        ax.errorbar(xs, y[:, 0], abs(y[:, 1:].T - y[:, 0]), fmt=mk, color=col, ms=6, lw=1.5, label=name if lab else None, mec="white", mew=.6)
    ax.set_xticks(range(len(x))); ax.axhline(0, color="#999", lw=.8)

def small_world(D="0.1"):
    S = json.load(open(os.path.join(OUT, "summary_small_world.json")))
    G = ["full", "k40_p1", "k20_p1", "k10_p1", "k10_p0.3", "k10_p0.1", "k10_p0", "k10_p1_T"]
    L = ["all-to-all", "k=40\nrandom", "k=20\nrandom", "k=10\nrandom", "k=10\np=0.3", "k=10\np=0.1", "k=10\nlocal ring", "k=10 random,\nshort delays"]
    fig, ax = plt.subplots(4, 1, figsize=(9.5, 11), sharex=True)
    for a, k, t in zip(ax, ("align", "locking", "lag", "leak_cell"),
                       ("Alignment of uncued stored cells with the cue (in phase = 1)", "Locking of uncued stored cells to the cue (any constant lag allowed)",
                        "Lag behind the cue (rad, negative = late)", "Leakage: locking of single unstored cells to the cue")):
        panel(a, G, lambda g, c: S[f"{g}|{c}|learned|{D}"][k], k == "align"); a.set_title(t, loc="left", fontsize=10)
    for a in ax[[0, 1, 3]]: a.set_ylim(-.05, 1)
    ax[-1].set_xticklabels(L); fig.legend(loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(os.path.join(FIG, "small_world_recall.png"), dpi=170); plt.close(fig)

def modular(D="0.1"):
    S = json.load(open(os.path.join(OUT, "summary_modular.json")))
    mus = ["0", "0.02", "0.05", "0.1", "0.2", "0.75"]
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 7), sharex=True, sharey=True)
    for a, (m, k, t) in zip(ax.ravel(), (("separate", "lock_cued", "Separate memories: the cued memory"), ("separate", "lock_others", "Separate memories: the three other memories"),
                                       ("linked", "lock_mem1", "Linked memories: the partner in another module"), ("linked", "lock_others", "Linked memories: the two unrelated memories"))):
        for i, (c, (col, mk, name)) in enumerate(ST.items()):
            if f"{m}|0|{c}|cue|{D}" not in S: continue
            y = np.array([S[f"{m}|{u}|{c}|cue|{D}"][k] for u in mus])
            a.errorbar(np.arange(6) + (i - 2) * .11, y[:, 0], abs(y[:, 1:].T - y[:, 0]), fmt=mk, color=col, ms=6, lw=1.5, mec="white", mew=.6, label=name if a is ax[0, 0] else None)
        a.set_title(t, loc="left", fontsize=10); a.axhline(0, color="#999", lw=.8); a.set_ylim(-.3, 1)
    for a in ax[1]: a.set_xticks(range(6)); a.set_xticklabels(["0", "2 %", "5 %", "10 %", "20 %", "75 %\n(random)"]); a.set_xlabel("Share of links that join different modules")
    for a in ax[:, 0]: a.set_ylabel("Locking to the cue")
    fig.legend(loc="upper center", ncol=3, frameon=False); fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig(os.path.join(FIG, "modular_recall.png"), dpi=170); plt.close(fig)

if __name__ == "__main__":
    small_world()
    if os.path.exists(os.path.join(OUT, "summary_modular.json")): modular()
