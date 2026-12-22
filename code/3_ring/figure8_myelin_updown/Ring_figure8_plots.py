"""
Figure 8 plots for the myelination/demyelination rule. No new simulations: reads
results_vmax0.5/, results_vmax1/ and results_vmax5/ written by Ring_figure8_myelin_updown.py.

  python Ring_figure8_plots.py [folder holding the results directories] [prefix]
  prefix "results" (default, omega sd 0.1) or "results_sd0.01" (omega sd 0.01)

Outputs (sd 0.01 files carry the suffix _sd0.01)
  fig8_states.png               the counterpart of Karimian Fig. 8: state maps, and for one
                                cell per state its phase profile, K matrix, K matrix
                                re-ordered by phase, and mean |K| against ring offset
  results_vmax*/fig8_K_atlas.png  K matrix + phase profile for EVERY map cell
                                (counterpart of the paper's supplementary Fig. S3c)
  k_summary.json                K statistics per state, over all trials
Matrix shown for a cell = lowest-numbered trial with the cell's most common label (the
same trial whose profile is coloured in the Fig. 7 atlas). Labels use the paper's r2.
"""
import json
import os
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
PREFIX = sys.argv[2] if len(sys.argv) > 2 else "results"
SUFFIX = PREFIX[len("results"):]
SD = SUFFIX[len("_sd"):] or "0.1"
VMAXES = ["0.5", "1", "5"]
RHO = [0, 0.14, 0.5, 1, 2, 3, 4, 5, 6, 8, 10]
EPS = [0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10]
N = 100
COLORS = {"0,s": "#3b4fa0", "0,d": "#e02020", "1,d": "#f2e22a", "1.5,d": "#8ec63f",
          "0.5,d": "#ff7fbf", "2,d": "#a569bd", "erratic": "#999999"}
DOTS = dict(COLORS, **{"1,d": "#a89600", "1.5,d": "#5e9e1f", "0.5,d": "#d0408c",
                       "erratic": "#555555"})        # darker steps for thin marks
KW = dict(cmap="RdBu_r", vmin=-1, vmax=1, origin="lower", interpolation="nearest",
          extent=(0.5, N + 0.5, 0.5, N + 0.5))


def name(lab):
    return "erratic" if lab == "erratic" else "{" + lab + "}"


def load(vm):
    by = {}
    with open(os.path.join(ROOT, f"{PREFIX}_vmax{vm}", "trials.jsonl")) as f:
        for d in map(json.loads, f):
            by.setdefault((d["ri"], d["ei"]), []).append(d)
    return by


def cell(by, ri, ei):
    return by[(ri, ei) if ei else (0, 0)]            # eps_v = 0: rho is irrelevant


def representative(vm, by, ri, ei):
    ts = cell(by, ri, ei)
    lab, n = Counter(d["label_paper"] for d in ts).most_common(1)[0]
    if not ei:
        ri = 0
    m = np.load(os.path.join(ROOT, f"{PREFIX}_vmax{vm}", "matrices",
                             f"r{ri:02d}_e{ei}_{lab.replace(',', '')}.npz"))
    rec = next(d for d in ts if d["trial"] == int(m["trial"]))
    return lab, n, len(ts), m["K"], m["offsets"], rec


def choose_panels(data):
    """One cell per state: the cell where the largest share of trials has that state
    (ties: v changing, then eps_v nearest 0.06, then smallest rho). Slowest first."""
    best = {}
    for vm, by in data.items():
        for (ri, ei), ts in by.items():
            lab, n = Counter(d["label_paper"] for d in ts).most_common(1)[0]
            key = (-n / len(ts), ei == 0, abs(ei - 4), ri)
            if lab not in best or key < best[lab][0]:
                best[lab] = (key, vm, ri, ei, float(np.mean([d["v_mean"] for d in ts])))
    cells = sorted(best.values(), key=lambda b: b[4])
    return [("abcdefghij"[k], vm, ri, ei) for k, (_, vm, ri, ei, _v) in enumerate(cells)]


def draw_map(ax, vm, by, panels):
    used = set()
    for ei in range(len(EPS)):
        for ri in range(len(RHO)):
            c = Counter(d["label_paper"] for d in cell(by, ri, ei)).most_common(2)
            n = sum(1 for _ in cell(by, ri, ei))
            used.add(c[0][0])
            ax.add_patch(plt.Rectangle((ri - .5, ei - .5), 1, 1, fc=COLORS.get(c[0][0], "k"),
                                       ec="white", lw=1))
            if len(c) > 1 and c[0][1] < 0.7 * n and c[1][1] >= 0.5 * (n - c[0][1]):
                used.add(c[1][0])
                ax.plot(ri, ei, "o", ms=8, mfc=COLORS.get(c[1][0], "k"), mec="white", mew=1.2)
    for p, v, ri, ei in panels:
        if v == vm:
            ax.text(ri + .33, ei + .27, p, fontsize=11, weight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="0.2", lw=0.8))
    ax.set_xlim(-.5, len(RHO) - .5)
    ax.set_ylim(-.5, len(EPS) - .5)
    ax.set_xticks(range(len(RHO)), [f"{r:g}" for r in RHO])
    ax.set_yticks(range(len(EPS)), [f"{e:.2f}" for e in EPS])
    ax.set_xlabel(r"$\rho=\varepsilon_{up}/\varepsilon_{down}$")
    ax.set_ylabel(r"$\varepsilon_v=\varepsilon_{down}$")
    ax.set_title(f"State map, v_max = {vm} (T ≥ {1 / float(vm):g})", fontsize=11)
    return used


def profile(ax, off, lab, ms=3.5):
    ax.plot(np.arange(1, N + 1), np.abs(off), ".", ms=ms, color=DOTS.get(lab, "k"))
    ax.set_xlim(0.5, N + .5)
    ax.set_ylim(-.15, np.pi + .15)
    ax.set_yticks([0, np.pi / 2, np.pi], ["0", "π/2", "π"])


def states(data):
    panels = choose_panels(data)
    nc = len(panels)
    fig = plt.figure(figsize=(1.6 + 2.9 * nc, 17.5))
    gs = fig.add_gridspec(5, nc, height_ratios=[1.35, .75, 1, 1, .7], hspace=.42, wspace=.3,
                          left=.055, right=.93, top=.93, bottom=.045)
    gm = gs[0, :].subgridspec(1, 3, wspace=.2)
    used = set()
    for c, vm in enumerate(VMAXES):
        used |= draw_map(fig.add_subplot(gm[c]), vm, data[vm], panels)
    fig.legend(handles=[plt.Line2D([], [], marker="s", ls="", ms=10, color=COLORS[k], label=name(k))
                        for k in COLORS if k in used], loc="upper right",
               bbox_to_anchor=(.995, .93), fontsize=10, frameon=False)
    for c, (p, vm, ri, ei) in enumerate(panels):
        lab, n, tot, K, off, rec = representative(vm, data[vm], ri, ei)
        ax = fig.add_subplot(gs[1, c])
        profile(ax, off, lab)
        ax.set_title(f"({p}) {name(lab)}, {n}/{tot} trials\nv_max={vm}, ρ={RHO[ri]:g}, "
                     f"ε_v={EPS[ei]:g}, T={1 / rec['v_mean']:.1f}", fontsize=10.5)
        a2 = fig.add_subplot(gs[2, c])
        im = a2.imshow(K, **KW)
        o = np.argsort(off, kind="stable")
        a3 = fig.add_subplot(gs[3, c])
        a3.imshow(K[np.ix_(o, o)], **KW)
        a4 = fig.add_subplot(gs[4, c])
        a4.plot(range(1, N), abs_by_offset(K), color="0.2", lw=1.8)
        a4.set_ylim(0, 1.05)
        a4.set_xlabel("ring offset (i − j) mod 100")
        ax.set_xlabel("oscillator index i")
        a2.set_xlabel("oscillator j")
        a3.set_xlabel("j, sorted by phase")
        if c == 0:
            ax.set_ylabel("phase profile |Δφ₁,ᵢ|")
            a2.set_ylabel("K_ij in ring order\noscillator i")
            a3.set_ylabel("same K_ij, sorted by phase\ni, sorted by phase")
            a4.set_ylabel("mean |K_ij|")
    cb = fig.colorbar(im, cax=fig.add_axes([.945, .27, .01, .22]))
    cb.set_label("K_ij (mean of last 100 steps)")
    fig.suptitle("Figure 8 with the myelination/demyelination rule: coupling matrices of the Figure 7 states "
                 f"(ω sd {SD})",
                 fontsize=15, y=.975)
    out = os.path.join(ROOT, f"fig8_states{SUFFIX}.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("saved", out)


def atlas(vm, by):
    rows, cols = len(EPS) - 1, len(RHO)
    fig = plt.figure(figsize=(2.15 * cols, 3.35 * (rows + 1)))
    outer = fig.add_gridspec(rows + 1, cols, wspace=.12, hspace=.2, left=.035, right=.99,
                             top=.95, bottom=.02)

    def pair(spec, ri, ei, first):
        g = spec.subgridspec(2, 1, height_ratios=[2, 1], hspace=.06)
        lab, n, tot, K, off, rec = representative(vm, by, ri, ei)
        a, b = fig.add_subplot(g[0]), fig.add_subplot(g[1])
        im = a.imshow(K, aspect="auto", **KW)
        a.set_xticks([]); a.set_yticks([])
        rho = "any" if ei == 0 else f"{RHO[ri]:g}"
        a.set_title(f"ρ={rho}, ε_v={EPS[ei]:g}\n{name(lab)} {n}/{tot}, T={1 / rec['v_mean']:.1f}", fontsize=8.5)
        for s in a.spines.values():
            s.set(color=COLORS.get(lab, "k"), lw=3)
        profile(b, off, lab, 2.2)
        b.set_xticks([])
        b.tick_params(labelsize=7)
        if first:
            a.set_ylabel("K_ij", fontsize=9); b.set_ylabel("|Δφ₁,ᵢ|", fontsize=9)
        else:
            b.set_yticklabels([])
        return im
    for r in range(rows):
        for ri in range(cols):
            pair(outer[r, ri], ri, rows - r, ri == 0)
    im = pair(outer[rows, 0], 0, 0, True)
    fig.text(.14, .075, "Each cell: K matrix in ring order (row i, column j, index 1 at the bottom left) above the phase profile of the\n"
             "same trial. Frame and dots carry the state color. The trial is the first one with the cell's most common label;\n"
             "n/50 is how many trials share it. T = L/v is the final round-trip time. Bottom row: ε_v = 0, v frozen at 0.14.",
             fontsize=12, va="center")
    cb = fig.colorbar(im, cax=fig.add_axes([.68, .072, .25, .01]), orientation="horizontal")
    cb.set_label("K_ij (mean of last 100 steps)", fontsize=11)
    fig.suptitle(f"K matrix and phase profile in every cell, myelination/demyelination rule, v_max = {vm}, ω sd {SD}",
                 fontsize=16, y=.985)
    out = os.path.join(ROOT, f"{PREFIX}_vmax{vm}", "fig8_K_atlas.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("saved", out)


def abs_by_offset(K):
    """Mean |K_ij| along each diagonal (i - j) mod N = 1..N-1. Signs cancel there because
    the clusters interleave, so the paper's weak stripes only show in |K|."""
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % N
    return np.array([np.abs(K[idx == h]).mean() for h in range(1, N)])


def count_stripes(K, depth=0.12):
    """Number of dips in mean |K| against ring offset, each at least `depth` deep on
    both sides (paper: 2m stripes of weak connections for state {m,d})."""
    y = np.convolve(np.pad(abs_by_offset(K), 2, mode="edge"), np.ones(5) / 5, "valid")
    n, lo, hi, falling = 0, y[0], y[0], True
    for x in y:                                    # hysteresis peak/dip follower
        if falling:
            hi, lo = max(hi, x) if lo == hi else hi, min(lo, x)
            if x > lo + depth and hi > lo + depth:
                n, falling, hi = n + 1, False, x
        else:
            hi = max(hi, x)
            if x < hi - depth:
                falling, lo = True, x
    return n


def stripes(data):
    """Stripe count of every stored matrix, by state."""
    res = {}
    for vm in data:
        d = os.path.join(ROOT, f"{PREFIX}_vmax{vm}", "matrices")
        for f in sorted(os.listdir(d)):
            m = np.load(os.path.join(d, f))
            if vm != VMAXES[0] and m["eps_v"] == 0:
                continue                           # same runs for every v_max
            res.setdefault(str(m["label"]), Counter())[count_stripes(m["K"])] += 1
    for lab, c in sorted(res.items()):
        print("stripes", lab, dict(sorted(c.items())))
    return {k: {str(a): b for a, b in sorted(c.items())} for k, c in res.items()}


def summary(data):
    keys = ["K_mean", "K_abs", "frac_pos", "frac_neg", "frac_weak", "asym", "minority",
            "K_within", "K_between"]
    res = {}
    for vm, by in data.items():
        groups = {}
        for ts in by.values():
            for d in ts:
                groups.setdefault(d["label_paper"], []).append(d)
        res[vm] = {}
        for lab, ts in sorted(groups.items(), key=lambda x: -len(x[1])):
            res[vm][lab] = dict(n=len(ts), **{k: round(float(np.median(
                [d[k] for d in ts if d[k] is not None])), 3) for k in keys})
            print(vm, lab, res[vm][lab])
    with open(os.path.join(ROOT, f"k_summary{SUFFIX}.json"), "w") as f:
        json.dump(dict(note="medians over all trials with the label, all cells pooled; stripes = "
                       "{state: {number of weak stripes: number of stored matrices}}",
                       stripes=stripes(data), **res), f, indent=1)


if __name__ == "__main__":
    data = {vm: load(vm) for vm in VMAXES}
    summary(data)
    states(data)
    for vm in VMAXES:
        atlas(vm, data[vm])
