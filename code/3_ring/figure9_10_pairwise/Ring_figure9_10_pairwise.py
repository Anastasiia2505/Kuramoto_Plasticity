r"""
Karimian et al. 2019 (arXiv 1902.06272), Figures 9 and 10 with the paper's own pairwise velocity rule.

  Figure 9   v_ij, pairwise conduction velocity, mean of the last 100 steps
  Figure 10  D_ij, functional connectivity (Eq. 8): cos(theta_i - theta_j), mean of the last 100 steps

No simulations here. Both matrices were stored by the Figure 8 runs
(results/3_ring/figure8_pairwise/sd0.01_50trials: omega sd 0.01, alpha_v 0..1, 50 trials per point), so
panels show the same trials as the Figure 8 panels.

Usage: python Ring_figure9_10_pairwise.py     (after digitise_paper_S3.py, for the paper's values)
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "..", "..", "results", "3_ring")
OUT = os.path.join(RESULTS, "figure9_10_pairwise")
FIG8 = os.path.join(HERE, "..", "figure8_pairwise")
RUNS = os.path.join(RESULTS, "figure8_pairwise", "sd0.01_50trials")
sys.path.insert(0, FIG8)
sys.argv = [sys.argv[0], RUNS]                     # the Figure 8 module reads its folder from argv
import Ring_figure8_pairwise_plots as p8            # noqa: E402  state colours, voting, cached matrices

plt, sim, A, E = p8.plt, p8.sim, p8.A, p8.E
OFF = ~np.eye(sim.N, dtype=bool)
IN_PHASE = 0.65
OURS, PAPER = "#2b3a8c", "#c2571a"
KIND = {"v": dict(idx=2, cmap="YlGnBu", lim=(0, 1), sym=r"$v_{ij}$", what="Conduction velocity"),
        "D": dict(idx=3, cmap="RdBu_r", lim=(-1, 1), sym=r"$D_{ij}$", what="Functional connectivity")}


def save(fig, fname):
    fig.savefig(os.path.join(OUT, fname), dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("saved", fname)


def show(ax, M, kind):
    M = M.astype(float).copy()
    if kind == "v":
        np.fill_diagonal(M, np.nan)                # no self-connection; the stored value is just v(0)
    k = KIND[kind]
    im = ax.imshow(M, origin="lower", cmap=k["cmap"], vmin=k["lim"][0], vmax=k["lim"][1],
                   extent=(.5, sim.N + .5, .5, sim.N + .5), interpolation="nearest")
    ax.set_xticks([1, 50, 100]); ax.set_yticks([1, 50, 100])
    return im


def fig_layout(votes, reps, kind, fname, number):
    """The paper's layout: panels b-e at the points its arrows mark, plus f, g for our extra states."""
    k = KIND[kind]
    places = [("c", 0, 0.09, 0, 0), ("d", 0.9, 0.09, 0, 3), ("b", 0, 0.0, 1, 0), ("e", 0.5, 0.01, 1, 3),
              ("f", 0.2, 0.05, 2, 0), ("g", 0.4, 0.05, 2, 3)]
    fig = plt.figure(figsize=(13, 10.4))
    gs = fig.add_gridspec(3, 4, width_ratios=[1, .95, .95, 1], hspace=.42, wspace=.42)
    ax = fig.add_subplot(gs[:2, 1:3])
    used = p8.draw_map(ax, votes, p8.A_PAPER, disk=8)
    ax.set_title("(a) State at each grid point", fontsize=10)
    p8.legend(ax, used, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=5, fontsize=8)
    for tag, a, e, r, c in places:
        q = fig.add_subplot(gs[r, c])
        im = show(q, reps[(a, e)][k["idx"]], kind)
        head = r"$\varepsilon_v$=0 (any $\alpha_v$)" if e == 0 else rf"$\alpha_v$={a:g}, $\varepsilon_v$={e:g}"
        extra = "  [not a paper panel]" if tag in "fg" else ""
        q.set_title(f"({tag}) {head}{extra}\n{p8.share(votes[(a, e)])}, mean {k['sym']} = "
                    f"{round(reps[(a, e)][k['idx']].astype(float)[OFF].mean(), 2) + 0.0:.2f}", fontsize=9)
        q.set_xlabel("oscillator j"); q.set_ylabel("oscillator i")
        ax.text(p8.A_PAPER.index(a), E.index(e), tag, ha="center", va="center", fontsize=9, weight="bold",
                bbox=dict(boxstyle="circle,pad=.15", fc="white", ec=p8.INK, lw=.8))
    fig.colorbar(im, cax=fig.add_axes([.36, .2, .3, .014]), orientation="horizontal",
                 label=f"{k['what']} {k['sym']}, mean of last 100 steps")
    fig.suptitle(f"Karimian Figure {number} with the pairwise Hebbian velocity rule, 50 trials per point, "
                 f"{p8.TAG}", y=.95, fontsize=11)
    save(fig, fname)


def fig_grid(votes, reps, kind, fname, supp):
    k = KIND[kind]
    fig, axes = plt.subplots(len(E), len(A), figsize=(1.25 * len(A), 1.25 * len(E)))
    used = set()
    for x, a in enumerate(A):
        for y, e in enumerate(E):
            ax = axes[len(E) - 1 - y, x]
            im = show(ax, reps[(a, e)][k["idx"]], kind)
            lab = votes[(a, e)]["characteristic"]
            used.add(lab)
            for s in ax.spines.values():
                s.set(color=p8.PALETTE[lab], linewidth=2.5)
            ax.tick_params(length=0, labelbottom=False, labelleft=False)
            if x == 0:
                ax.set_ylabel(f"{e:.2f}", rotation=0, ha="right", va="center")
            if y == 0:
                ax.set_xlabel(f"{a:g}")
    fig.subplots_adjust(wspace=.1, hspace=.1, bottom=.08, top=.93)
    fig.text(.5, .047, r"$\alpha_v$", ha="center", fontsize=12)
    fig.text(.07, .5, r"$\varepsilon_v$", va="center", fontsize=12)
    fig.colorbar(im, cax=fig.add_axes([.92, .3, .012, .4]), label=k["sym"])
    p8.legend(axes[-1, len(A) // 2], used, loc="upper center", bbox_to_anchor=(.5, -.68), ncol=len(used))
    fig.suptitle(f"{k['what']} {k['sym']} at every grid point (compare the paper's Fig. {supp}). "
                 "Frame colour = state", y=.96, fontsize=12)
    save(fig, fname)


def paper_values():
    with open(os.path.join(OUT, "paper_S3_digitised.csv")) as f:
        return {(float(r["alpha_v"]), float(r["eps_v"])): tuple(float(r[k]) for k in ("v_p90", "D_mean", "D_mean_ours_same_reading"))
                for r in csv.DictReader(f)}


def cell_stats(reps):
    out = {}
    for c, (_, K, v, D) in reps.items():
        K, v, D = (M.astype(float)[OFF] for M in (K, v, D))
        out[c] = dict(v_p90=np.percentile(v, 90), D_inphase=(D > IN_PHASE).mean(), D_mean=D.mean(),
                      D_neg=(D < 0).mean(), D_in_Kpos=D[K > 0].mean(), D_in_Kneg=D[K < 0].mean())
    return out


def fig_compare(ours, paper, col, ylabel, title, fname, diagonal=False):
    """One dot per eps_v >= 0.02 (the rate barely matters there), line = mean."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    if diagonal:
        ax.plot([.1, 1], [.1, 1], color="#9aa1ab", lw=1, ls="--")
        ax.text(.80, .70, r"$v=\alpha_v$", color=p8.MUTED)
    es = [e for e in E if e >= .02]
    for src, colour, name, dx in ((lambda a, e: paper[(a, e)][col], PAPER, "Paper, read from Fig. S3", -.008),
                                  (ours, OURS, "Our runs", .008)):
        m = [np.mean([src(a, e) for e in es]) for a in p8.A_PAPER]
        for a in p8.A_PAPER:
            ax.plot([a + dx] * len(es), [src(a, e) for e in es], "o", ms=3.5, mew=0, alpha=.35, color=colour)
        ax.plot(p8.A_PAPER, m, "-o", color=colour, lw=2, ms=6, mec="white", label=name)
    ax.set(xlabel=r"$\alpha_v$", ylabel=ylabel, ylim=(0, 1.04), xlim=(-.03, 1.03))
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="y", color="#e5e7eb", lw=.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    save(fig, fname)


def weak_stripes(D):
    """Ring offsets where mean |D_ij| has a minimum below 0.3."""
    i = np.arange(sim.N)
    c = np.array([np.abs(D.astype(float)[i, (i + h) % sim.N]).mean() for h in range(sim.N)])
    return [h for h in range(1, sim.N - 1) if c[h] < .3 and c[h] <= c[h - 1] and c[h] < c[h + 1]]


def main():
    by = p8.group(sim.load(RUNS))
    votes = {c: p8.vote([p8.label_eq7(d) for d in ds]) for c, ds in by.items()}
    reps = p8.representatives(by, votes)           # read from the stored representatives.npz
    fig_layout(votes, reps, "v", "fig9_layout.png", 9)
    fig_layout(votes, reps, "D", "fig10_layout.png", 10)
    fig_grid(votes, reps, "v", "fig9_v_grid.png", "S3d")
    fig_grid(votes, reps, "D", "fig10_D_grid.png", "S3e")

    stats, paper = cell_stats(reps), paper_values()
    fig_compare(lambda a, e: stats[(a, e)]["v_p90"], paper, 0, r"90th percentile of $v_{ij}$",
                r"Fast connections settle at $v \approx \alpha_v$, in the paper too", "fig9_v_vs_paper.png", True)
    fig_compare(lambda a, e: paper[(a, e)][2], paper, 1, r"mean $D_{ij}$, both read from printed colours",
                r"The paper's networks are more in phase than ours from $\alpha_v$ = 0.2 up", "fig10_D_vs_paper.png")
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        keys = list(next(iter(stats.values())))
        w.writerow(["alpha_v", "eps_v", "state", "share", "v_mean_50trials", "D_mean_50trials"]
                   + [f"{k}_example" for k in keys] + ["paper_v_p90", "paper_D_mean", "D_mean_same_reading"])
        for c in sorted(by):
            r = votes[c]
            w.writerow([*c, r["characteristic"], r["counts"][r["characteristic"]] / r["n_trials"]]
                       + [round(float(np.mean([d[q] for d in by[c]])), 3) for q in ("v_mean", "D_mean")]
                       + [round(float(stats[c][k]), 3) for k in keys] + list(paper.get(c, ("", "", ""))))
    for c in ((0, 0.0), (0, 0.05), (0.1, 0.05)):
        print("weak D stripes", c, votes[c]["characteristic"], weak_stripes(reps[c][3]))


if __name__ == "__main__":
    main()
