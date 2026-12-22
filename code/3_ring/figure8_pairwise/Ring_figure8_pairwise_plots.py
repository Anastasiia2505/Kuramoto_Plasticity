"""
Figures for the Figure 8 replication with the pairwise Hebbian velocity rule.
Reads trials.jsonl from Ring_figure8_pairwise.py; re-simulates one representative
trial per grid cell (same seed, so identical) to get its full matrices, and caches
them in representatives.npz.

Outputs, all in the results folder:
  fig8_layout.png          the paper's Figure 8 layout: state map + K_ij of four states
  fig8_phase_profiles.png  phase profile |dphi_1,i| in every grid cell
  fig8_K_grid.png          K_ij in every grid cell (compare the paper's Fig. S3c)
  fig8_state_details.png   phase profile, K_ij, v_ij and D_ij side by side, 8 points
  fig8_state_map.png       vote maps: r2 as in Eq. 7, and the sqrt(|r' - r1|) check
  fig8_K_stripes.png       |K_ij| against ring offset for {1,d} and {1.5,d}
  voting.json, summary.csv vote counts and mean matrix statistics per cell

Representative trial of a cell = lowest-numbered trial carrying the majority label.

Usage: python Ring_figure8_pairwise_plots.py [outdir]
"""
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

import Ring_figure8_pairwise as sim

OUT = sys.argv[1] if len(sys.argv) > 1 else "results_sd0.01_50trials"
with open(os.path.join(OUT, "config.json")) as f:
    CONFIG = json.load(f)
A, E = CONFIG["alpha_v"], CONFIG["eps_v"]
sim.OMEGA_STD = CONFIG["omega_std"]                # used when re-simulating representatives
TAG = rf"$\omega\sim N(1,$ sd ${sim.OMEGA_STD:g})$"
A_PAPER = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]   # columns of Fig. S3

INK, MUTED = "#1f2328", "#6b7280"
# state colours follow the paper's Figure 1/7/8; the extra states are ours
PALETTE = {"0,s": "#3b4fa0", "0,d": "#e02020", "1,d": "#f2e22a", "1.5,d": "#8ec63f",
           "0.5,d": "#ff7fbf", "2,d": "#a569bd", "1,s": "#ff9f1c", "0.5,s": "#85c1e9",
           "1.5,s": "#17a589", "2,s": "#7d3c98", "erratic": "#999999"}
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def name(label):
    return "erratic" if label == "erratic" else "{" + label + "}"


def label_eq7(d):
    return d["label_paper"]


def label_sqrt(d):
    """Sensitivity check: r2 = sqrt(|r' - r1|), i.e. Eq. 7 without the square on the right."""
    best, lab = -1.0, None
    for k, s in d["scores"].items():
        m = k.split("|")[0]
        for val, c in ((s["r1"], "s"), (np.sqrt(s["r2p"]), "d")):
            if val > best:
                best, lab = val, f"{m},{c}"
    return lab if best >= sim.ERRATIC_THRESHOLD else "erratic"


def vote(labels):
    """Paper Sec. II.B.3: characteristic >= 70 %, else secondary >= 50 % of the rest."""
    n, counts = len(labels), Counter(labels)
    base = dict(n_trials=n, counts=dict(counts.most_common()))
    if counts["erratic"] > n / 2:
        return dict(result="erratic", characteristic="erratic", secondary=None, **base)
    ch, c = Counter(x for x in labels if x != "erratic").most_common(1)[0]
    if c / n >= 0.70:
        return dict(result="characterized", characteristic=ch, secondary=None, **base)
    rest = [x for x in labels if x != ch]
    sec, s = Counter(rest).most_common(1)[0]
    if s / len(rest) >= 0.50:
        return dict(result="with_secondary", characteristic=ch, secondary=sec, **base)
    return dict(result="uncharacterizable", characteristic=ch, secondary=None, **base)


def group(trials):
    """(alpha_v, eps_v) -> trials; the frozen eps_v = 0 row is shared by every alpha_v."""
    by = defaultdict(list)
    for d in sorted(trials, key=lambda d: d["trial"]):
        for a in (A if d["eps_v"] == 0 else [d["alpha_v"]]):
            by[(a, d["eps_v"])].append(d)
    return by


def _rep(job):
    a, e, trial = job
    win, K, v = sim.simulate(a, e, sim.BASE_SEED + trial)
    return job, K, v, sim.functional(win)


def representatives(by, votes):
    """Matrices of the representative trial of each cell, cached on disk."""
    path = os.path.join(OUT, "representatives.npz")
    jobs = {}
    for (a, e), ds in by.items():
        lab = votes[(a, e)]["characteristic"]
        t = next(d["trial"] for d in ds if label_eq7(d) == lab)
        jobs[(a, e)] = (0 if e == 0 else a, e, t)
    todo = sorted(set(jobs.values()))
    if os.path.exists(path):
        z = np.load(path)
        if [tuple(q) for q in z["jobs"]] == [(float(a), float(e), float(t)) for a, e, t in todo]:
            cache = {j: (z["K"][i], z["v"][i], z["D"][i]) for i, j in enumerate(todo)}
            return {c: (jobs[c][2], *cache[jobs[c]]) for c in jobs}
    with Pool(os.cpu_count() or 1) as pool:
        got = {j: (K, v, D) for j, K, v, D in pool.imap_unordered(_rep, todo)}
    np.savez_compressed(path, jobs=np.array(todo, float),
                        **{q: np.array([got[j][i] for j in todo], np.float16)
                           for i, q in enumerate(("K", "v", "D"))})
    return {c: (jobs[c][2], *got[jobs[c]]) for c in jobs}


def draw_map(ax, votes, cols, disk=9):
    used = set()
    for x, a in enumerate(cols):
        for y, e in enumerate(E):
            r = votes[(a, e)]
            used.add(r["characteristic"])
            ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, fc=PALETTE[r["characteristic"]],
                                   ec="white", lw=0.6))
            fc = None
            if r["result"] == "with_secondary":
                fc = PALETTE[r["secondary"]]
                used.add(r["secondary"])
            elif r["result"] == "uncharacterizable":
                fc = "white"
            if fc:
                ax.plot(x, y, "o", ms=disk, mfc=fc, mec="white", mew=1.2)
    ax.set(xlim=(-.5, len(cols) - .5), ylim=(-.5, len(E) - .5),
           xlabel=r"$\alpha_v$", ylabel=r"$\varepsilon_v$")
    ax.set_xticks(range(len(cols)), [f"{a:g}" for a in cols])
    ax.set_yticks(range(len(E)), [f"{e:.2f}" for e in E])
    ax.tick_params(length=0)
    if 1 in cols and 2 in cols:                     # change of step beyond the S3 axis
        ax.axvline(cols.index(2) - .5, color=INK, lw=1.5)
    return used


def legend(ax, used, **kw):
    h = [plt.Line2D([], [], marker="s", ls="", ms=9, mfc=PALETTE[k], mec="none", label=name(k))
         for k in PALETTE if k in used]
    ax.legend(handles=h, frameon=False, **kw)


def show_K(ax, K):
    im = ax.imshow(K, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1,
                   extent=(.5, sim.N + .5, .5, sim.N + .5), interpolation="nearest")
    ax.set_xticks([1, 50, 100]); ax.set_yticks([1, 50, 100])
    return im


def draw_profile(ax, prof, ms=3):
    ax.plot(np.arange(1, sim.N + 1), prof, "o", ms=ms, mew=0, color="#2b3a8c")
    ax.set(ylim=(-.12, np.pi + .12), xlim=(0, sim.N + 1))
    ax.set_yticks([0, np.pi / 2, np.pi], ["0", "π/2", "π"])
    ax.set_xticks([1, 50, 100])


def save(fig, fname):
    fig.savefig(os.path.join(OUT, fname), dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("saved", fname, flush=True)


def share(r):
    lab = r["characteristic"]
    return f"{name(lab)} {r['counts'][lab]}/{r['n_trials']}"


def fig_layout(by, votes, reps):
    """Paper Figure 8: the points its arrows mark, on the 0..1 axis. {1,d} is taken at
    eps_v = 0, the only row where it is our characteristic state."""
    panels = [("c", 0, 0.09, 0, 0), ("d", 0.9, 0.09, 0, 3),
              ("b", 0, 0.0, 1, 0), ("e", 0.5, 0.01, 1, 3)]
    fig = plt.figure(figsize=(13, 7))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, .95, .95, 1], hspace=.38, wspace=.42)
    ax = fig.add_subplot(gs[:, 1:3])
    used = draw_map(ax, votes, A_PAPER, disk=8)
    ax.set_title("(a) State at each grid point", fontsize=10)
    legend(ax, used, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=5, fontsize=8)
    for tag, a, e, r, c in panels:
        q = fig.add_subplot(gs[r, c])
        t, K = reps[(a, e)][:2]
        im = show_K(q, K)
        head = r"$\varepsilon_v$=0 (any $\alpha_v$)" if e == 0 else rf"$\alpha_v$={a:g}, $\varepsilon_v$={e:g}"
        q.set_title(f"({tag}) {head}\n{share(votes[(a, e)])}", fontsize=9)
        q.set_xlabel("oscillator j"); q.set_ylabel("oscillator i")
        x, y = A_PAPER.index(a), E.index(e)
        ax.text(x, y, tag, ha="center", va="center", fontsize=9, weight="bold",
                bbox=dict(boxstyle="circle,pad=.15", fc="white", ec=INK, lw=.8))
    cax = fig.add_axes([.36, -.045, .3, .018])
    fig.colorbar(im, cax=cax, orientation="horizontal", label=r"$K_{ij}$, mean of last 100 steps")
    fig.suptitle("Karimian Figure 8 with the pairwise Hebbian velocity rule, "
                 f"{votes[(0, 0.0)]['n_trials']} trials per point, {TAG}", y=.97, fontsize=11)
    save(fig, "fig8_layout.png")


def fig_grid(by, votes, reps, kind):
    fig, axes = plt.subplots(len(E), len(A), figsize=(1.25 * len(A), 1.25 * len(E)))
    used = set()
    for x, a in enumerate(A):
        for y, e in enumerate(E):
            ax = axes[len(E) - 1 - y, x]
            t, K = reps[(a, e)][:2]
            lab = votes[(a, e)]["characteristic"]
            used.add(lab)
            if kind == "K":
                im = show_K(ax, K)
            else:
                draw_profile(ax, next(d for d in by[(a, e)] if d["trial"] == t)["abs_dphi"], 1.6)
            for s in ax.spines.values():
                s.set(color=PALETTE[lab], linewidth=2.5)
            ax.tick_params(length=0, labelbottom=False, labelleft=False)
            if x == 0:
                ax.set_ylabel(f"{e:.2f}", rotation=0, ha="right", va="center")
                if kind != "K" and y == 0:
                    ax.tick_params(labelleft=True, labelsize=6)
                    ax.yaxis.labelpad = 12
            if y == 0:
                ax.set_xlabel(f"{a:g}")
    fig.subplots_adjust(wspace=.1, hspace=.1, bottom=.08, top=.93)
    fig.text(.5, .035, r"$\alpha_v$  (0 to 1 is the axis of the paper's Fig. S3)", ha="center", fontsize=11)
    fig.text(.075, .5, r"$\varepsilon_v$", va="center", fontsize=12)
    what = (r"Coupling matrix $K_{ij}$" if kind == "K"
            else r"Phase profile $|\Delta\varphi_{1,i}|$ (0 to π) against oscillator index i")
    fig.suptitle(f"{what} in every grid cell, representative trial; frame colour = majority state; {TAG}",
                 fontsize=12, y=.965)
    legend(axes[0, -1], used, loc="upper left", bbox_to_anchor=(1.1, 1.05), fontsize=9)
    if kind == "K":
        fig.colorbar(im, cax=fig.add_axes([.92, .35, .01, .25]), label=r"$K_{ij}$")
    save(fig, "fig8_K_grid.png" if kind == "K" else "fig8_phase_profiles.png")


def fig_details(by, votes, reps):
    pts = [(0, 0.0), (0, 0.09), (0.2, 0.09), (0.3, 0.09), (0.4, 0.09), (0.5, 0.01),
           (0.6, 0.01), (0.9, 0.09)]
    fig, axes = plt.subplots(4, len(pts), figsize=(2.35 * len(pts), 9.4),
                             gridspec_kw=dict(hspace=.28, wspace=.35))
    for x, p in enumerate(pts):
        t, K, v, D = reps[p]
        a, e = p
        prof = next(d for d in by[p] if d["trial"] == t)["abs_dphi"]
        draw_profile(axes[0, x], prof, 2.5)
        head = r"$\varepsilon_v$=0" if e == 0 else rf"$\alpha_v$={a:g}, $\varepsilon_v$={e:g}"
        axes[0, x].set_title(f"{head}\n{share(votes[p])}", fontsize=9)
        ik = show_K(axes[1, x], K)
        off = ~np.eye(sim.N, dtype=bool)
        vv = np.where(off, v, np.nan).astype(float)
        top = max(float(np.nanmax(vv)), 0.15)
        iv = axes[2, x].imshow(vv, origin="lower", cmap="Blues", vmin=0, vmax=top,
                               extent=(.5, 100.5, .5, 100.5), interpolation="nearest")
        axes[2, x].set_title(f"white 0, dark {top:.2g}", fontsize=7.5, color=MUTED, pad=2)
        show_K(axes[3, x], D)
        for r in (2, 3):
            axes[r, x].set_xticks([1, 50, 100]); axes[r, x].set_yticks([1, 50, 100])
        axes[3, x].set_xlabel("oscillator j")
        if x:
            for r in range(4):
                axes[r, x].tick_params(labelleft=False)
    for r, s in enumerate((r"Phase profile $|\Delta\varphi_{1,i}|$", r"Coupling $K_{ij}$",
                           r"Velocity $v_{ij}$", r"Functional $D_{ij}$")):
        axes[r, 0].set_ylabel(s, fontsize=10)
    fig.colorbar(ik, ax=axes[1, :], fraction=.008, pad=.01)
    fig.colorbar(ik, ax=axes[3, :], fraction=.008, pad=.01)
    save(fig, "fig8_state_details.png")


def fig_map(votes, votes_sqrt):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw=dict(wspace=.18))
    used = draw_map(axes[0], votes, A) | draw_map(axes[1], votes_sqrt, A)
    axes[0].set_title(r"$r_2=|r'-r_1|$ (paper Eq. 7, used everywhere else)", fontsize=10)
    axes[1].set_title(r"Check: $r_2=\sqrt{|r'-r_1|}$, same trials", fontsize=10)
    legend(axes[1], used, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.text(.5, -.02, "cell = most common state; coloured disk = secondary state; white disk = no clear "
             "secondary (uncharacterizable)", ha="center", color=MUTED)
    save(fig, "fig8_state_map.png")


def fig_stripes(by):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    out = {}
    for ax, (a, e, lab) in zip(axes, [(0, 0.0, "1,d"), (0, 0.09, "1.5,d")]):
        curves = []
        for d in by[(a, e)]:
            if label_eq7(d) != lab:
                continue
            m = lab.split(",")[0]
            c = np.array(d["absK_by_offset"])
            # mirror trials whose wave travels the other way round the ring
            curves.append(c if d["scores"][f"{m}|1"]["r2p"] >= d["scores"][f"{m}|-1"]["r2p"] else c[::-1])
            ax.plot(np.arange(1, sim.N), curves[-1], color="#b9c0cc", lw=.5)
        med = np.median(curves, axis=0)
        ax.plot(np.arange(1, sim.N), med, color="#2b3a8c", lw=2)
        dips = [h + 1 for h in range(1, len(med) - 1)
                if med[h] < .5 and med[h] <= med[h - 1] and med[h] < med[h + 1]]
        out[lab] = dips
        ax.set_title(f"{name(lab)}: {len(dips)} stripes, at offsets {dips}", fontsize=10)
        ax.set(xlabel="ring offset j − i (oscillators)", ylim=(0, 1), xlim=(0, 100))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"mean $|K_{ij}|$ at that offset")
    fig.text(.5, -.06, "thin gray = single trials, thick blue = median over trials", ha="center", color=MUTED)
    save(fig, "fig8_K_stripes.png")
    return out


STATS = ["K_mean", "K_neg_frac", "K_weak_frac", "K_strong_frac", "K_asym", "D_mean", "KD_corr",
         "v_mean", "v_Kpos", "v_Kneg"]


def main():
    by = group(sim.load(OUT))
    votes = {c: vote([label_eq7(d) for d in ds]) for c, ds in by.items()}
    votes_sqrt = {c: vote([label_sqrt(d) for d in ds]) for c, ds in by.items()}
    with open(os.path.join(OUT, "voting.json"), "w") as f:
        json.dump([dict(alpha_v=a, eps_v=e, eq7=votes[(a, e)], sqrt_check=votes_sqrt[(a, e)])
                   for a, e in sorted(by)], f, indent=1)
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["alpha_v", "eps_v", "result", "characteristic", "share", "secondary"] + STATS)
        for a, e in sorted(by):
            r = votes[(a, e)]
            w.writerow([a, e, r["result"], r["characteristic"],
                        round(r["counts"][r["characteristic"]] / r["n_trials"], 2), r["secondary"]]
                       + [round(float(np.mean([d[k] for d in by[(a, e)] if d[k] is not None])), 3)
                          for k in STATS])
    print("stripes:", fig_stripes(by))
    fig_map(votes, votes_sqrt)
    reps = representatives(by, votes)
    fig_layout(by, votes, reps)
    fig_details(by, votes, reps)
    fig_grid(by, votes, reps, "K")
    fig_grid(by, votes, reps, "profile")


if __name__ == "__main__":
    main()
