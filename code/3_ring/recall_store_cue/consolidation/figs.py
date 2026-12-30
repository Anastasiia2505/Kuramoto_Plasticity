"""figures/ from summary.json"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "results", "3_ring", "recall_store_cue", "consolidation"))   # results folder of this repository
FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
S = json.load(open(os.path.join(OUT, "summary.json")))
TAU = [30, 100, 300, 1000]; NAME = {"fixed": "Fixed speed, v = 0.14", "pairwise": "Pairwise", "glial": "Glial", "updown": "Up/down"}
BLUE = {1: "#86b6ef", 4: "#2a78d6", 16: "#0d366b"}; INK, MUTE = "#222222", "#666666"        # one hue, light to dark = pull strength
MK = {1: "o", 4: "s", 16: "^"}
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#bbbbbb", "xtick.color": MUTE, "ytick.color": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True})

def base(a, k, right):
    f, p = S[k + "|frozen|frozen|0|0|60"]["align"], S[k + "|plastic|plastic|0|0|60"]["align"]
    a.axhspan(*f[1:], color="#e4e4e4", lw=0); a.axhline(f[0], color=INK, lw=1.5); a.axhline(p[0], color=INK, lw=1.5, ls=(0, (2, 2)))
    a.axhline(0, color="#999", lw=.8)

def lines(a, k, mode, gs):
    for i, g in enumerate(gs):
        y = np.array([S[f"{k}|{mode}|consol|{t}|{g}|60"]["align"] for t in TAU])
        a.errorbar(np.arange(4) + (i - 1) * .07, y[:, 0], abs(y[:, 1:].T - y[:, 0]), color=BLUE[g], marker=MK[g], ms=6, lw=2, elinewidth=1.2, mec="white", mew=.8, label=f"pull g = {g}")
    a.set_xticks(range(4)); a.set_xticklabels(TAU); a.set_xlim(-.3, 3.3); a.set_ylim(-.06, .75)

def sweep():
    rows = [("sw", "tagged|full|{}|0.1", "tagged", (1, 4, 16), "All-to-all, reference written once at the end of storage"),
            ("al", "always|full|{}|0.1", "always", (1, 4), "All-to-all, same equations all the time (no signal that storage is over)")]
    fig, ax = plt.subplots(2, 3, figsize=(10, 6.6), sharex=True, sharey=True)
    for r, (_, key, mode, gs, title) in zip(ax, rows):
        for a, c in zip(r, ("pairwise", "glial", "updown")):
            base(a, "tagged|full|" + c + "|0.1", False); lines(a, key.format(c), mode, gs); a.set_title(NAME[c], fontsize=9, color=MUTE)
        r[0].set_ylabel("Alignment of uncued cells"); r[0].text(0, 1.13, title, transform=r[0].transAxes, fontsize=10.5, weight="bold").set_in_layout(False)
    for a in ax[1]: a.set_xlabel(r"Slow time constant $\tau$ (time units)")
    h, l = ax[0, 0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=INK, lw=1.5), plt.Line2D([], [], color=INK, lw=1.5, ls=(0, (2, 2)))]; l += ["K, v frozen (95 % band)", "fully plastic, no reference"]
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False); fig.tight_layout(rect=(0, 0, 1, .92), h_pad=4); fig.savefig(os.path.join(FIG, "timescale_sweep.png"), dpi=170); plt.close(fig)

def small_world():
    fig, ax = plt.subplots(2, 4, figsize=(12, 6.4), sharex=True, sharey=True)
    for r, (n, g, t) in zip(ax, (("sw_random", "k10_p1", "10 random connections per cell"), ("sw_local", "k10_p0", "10 nearest neighbours per cell"))):
        for a, c in zip(r, NAME):
            k = f"{n}|{g}|{c}|0.1"; base(a, k, False); lines(a, k, "tagged", (1, 4, 16)); a.set_title(NAME[c], fontsize=9, color=MUTE)
        r[0].set_ylabel("Alignment of uncued cells"); r[0].text(0, 1.13, t, transform=r[0].transAxes, fontsize=10.5, weight="bold").set_in_layout(False)
    for a in ax[1]: a.set_xlabel(r"Slow time constant $\tau$ (time units)")
    h, l = ax[0, 0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=INK, lw=1.5), plt.Line2D([], [], color=INK, lw=1.5, ls=(0, (2, 2)))]; l += ["K, v frozen (95 % band)", "fully plastic, no reference"]
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False); fig.tight_layout(rect=(0, 0, 1, .92), h_pad=4); fig.savefig(os.path.join(FIG, "small_world.png"), dpi=170); plt.close(fig)

def second():
    X = [("frozen|0|0", "K, v\nfrozen"), ("plastic|0|0", "fully\nplastic"), ("tagged|1|0", "g = 1"), ("tagged|4|0", "g = 4"), ("tagged|16|0", "g = 16"), ("gated|4|half", "g = 4,\ngated"), ("gated|16|half", "g = 16,\ngated")]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for a, c in zip(ax, ("pairwise", "glial", "updown")):
        for i, (m, col, mk, lab) in enumerate((("A", "#2a78d6", "o", "first memory (A)"), ("B", "#eb6834", "s", "second memory (B), stored later"))):
            y = np.array([S[f"second{'_gated' if x[0] == 'g' else ''}|{c}|{x}|cue{m}"]["align"] for x, _ in X])
            a.errorbar(np.arange(7) + (i - .5) * .22, y[:, 0], abs(y[:, 1:].T - y[:, 0]), fmt=mk, color=col, ms=7, lw=1.4, mec="white", mew=.8, label=lab)
        a.axhline(0, color="#999", lw=.8); a.set_xticks(range(7)); a.set_xticklabels([x for _, x in X], fontsize=7.5); a.set_title(NAME[c], fontsize=9, color=MUTE); a.grid(axis="x", visible=False)
    ax[0].set_ylabel("Alignment of uncued cells of\nthe cued memory")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False); fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig(os.path.join(FIG, "second_memory.png"), dpi=170); plt.close(fig)

if __name__ == "__main__":
    sweep(); small_world(); second()
