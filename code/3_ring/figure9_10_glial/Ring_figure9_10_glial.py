"""
Karimian et al. 2019 (arXiv 1902.06272) Figures 9 and 10 with the glial velocity rule.

Both figures are read out of the SAME simulations as Figures 7 and 8:
  Figure 9   v_ij, conduction velocity, averaged over the last 100 steps
  Figure 10  D_ij = <cos(theta_i - theta_j)> over the last 100 steps (paper's Eq. 8)

../figure8_glial kept K_ij but only the mean of v_ij and |phase offset| of each trial.
So the trials drawn there (one per grid point and state) are replayed here with the same
code and seeds, and each replay is checked against the stored K_ij, label and phases.
Kernel, grid, classifier and representatives are imported from Ring_figure8_glial.py.

Usage (FIG8 = folder of the figure 8 results to replay):
  python Ring_figure9_10_glial.py OUTDIR --fig8 FIG8                 replay + check + plot
  python Ring_figure9_10_glial.py OUTDIR --fig8 FIG8 --plot          redraw from saved files
  DRIVE=sender python Ring_figure9_10_glial.py OUTDIR --fig8 FIG8_SENDER   A_j variant
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "figure8_glial"))
ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("--fig8", required=True)
ap.add_argument("--plot", action="store_true")
A = ap.parse_args()
sys.argv = [sys.argv[0], A.fig8]        # the figure 8 script reads its folder from argv
import Ring_figure8_glial as F8          # noqa: E402

N, ALPHAS, EPSS, STATE_COLOR = F8.N, F8.ALPHAS, F8.EPSS, F8.STATE_COLOR
SENDER = F8.DRIVE == "sender"
OFF = ~np.eye(N, dtype=bool)
CLUSTER_COLOR = ("#2a78d6", "#eb6834")
MATS = os.path.join(A.outdir, "v_D_representatives.npz")


def key(d):
    return f"{d['xi']}_{d['yi']}_{d['trial']}"


def replay(d):
    win, K, v, _ = F8.simulate(d["alpha_v"], d["eps_v"], F8.BASE_SEED + d["trial"])
    D = np.zeros((N, N))
    for ph in win:
        D += np.cos(ph[:, None] - ph[None, :]) / len(win)
    dphi = np.abs(np.angle(np.mean(np.exp(1j * (win - win[:, :1])), axis=0)))
    label = F8.classify(F8.scores(win), "paper")[0]
    return key(d), v, D, K, label, float(np.abs(dphi - d["abs_dphi"]).max())


def replay_all(by, K8):
    jobs = {}
    for ts in by.values():
        for s in {d["label_paper"] for d in ts}:
            d = F8.representative(ts, s)
            jobs[key(d)] = d
    out, bad, worst_phi, worst_K = {}, 0, 0.0, 0.0
    with Pool() as pool:
        for k, v, D, K, label, e in pool.imap_unordered(replay, jobs.values()):
            out["v_" + k], out["D_" + k] = v.astype(np.float32), D.astype(np.float32)
            bad += label != jobs[k]["label_paper"]
            worst_phi = max(worst_phi, e)
            worst_K = max(worst_K, float(np.abs(K - K8[k]).max()))
    msg = (f"{len(jobs)} trials replayed from {os.path.basename(A.fig8.rstrip('/'))}: {bad} labels differ, "
           f"largest |K - stored K| {worst_K:.4f}, largest phase-offset difference {worst_phi:.4f} rad")
    print(msg, flush=True)
    with open(os.path.join(A.outdir, "replay_check.txt"), "w") as f:
        f.write(msg + "\n")
    np.savez_compressed(MATS, **out)
    return out


def stripes(M):
    """Number of ring offsets (i - j mod N) around which |M| is weak: circular runs of
    the offset-averaged |M| below 0.5, as count_stripes.py does for K."""
    i = np.arange(N)
    off = (i[:, None] - i[None, :]) % N
    p = np.array([np.abs(M[off == h]).mean() for h in range(1, N)])
    p = np.convolve(np.pad(p, 2, mode="edge"), np.ones(5) / 5, "valid")
    return int((np.diff(np.r_[0, (p < 0.5).astype(int)]) == 1).sum())


def measures(d, v, D, K):
    side = np.array(d["side"])
    same, cross = np.equal.outer(side, side) & OFF, np.not_equal.outer(side, side)
    u = v if not SENDER else v.T                    # rows of u share the driving activity
    per = np.array([u[i, OFF[i]].mean() for i in range(N)])
    c = lambda M: float(M[cross].mean()) if cross.any() else None
    strong = OFF & (np.abs(K) > 0.5) & (np.abs(D) > 0.5)
    return dict(v_mean=float(v[OFF].mean()), v_min=float(v[OFF].min()), v_max=float(v[OFF].max()),
                v_between_axon_groups_sd=float(per.std()),
                v_within_axon_group_sd=float(max(u[i, OFF[i]].std() for i in range(N))),
                v_same_cluster=float(v[same].mean()), v_cross_cluster=c(v),
                D_same_cluster=float(D[same].mean()), D_cross_cluster=c(D),
                D_abs=float(np.abs(D[OFF]).mean()), D_stripes=stripes(D), K_stripes=stripes(K),
                sign_mismatch_K_D=float((np.sign(K) != np.sign(D))[strong].mean()),
                corr_K_D=float(np.corrcoef(K[OFF], D[OFF])[0, 1]))


def picks(by, votes):
    """Figure 8's representative trials, plus {0,d} inside the paper's alpha_v range (0 to 1)."""
    p = F8.pick_states(by, votes)
    k = max((c for c in by if c[1] > 0 and ALPHAS[c[0]] <= 1),
            key=lambda c: votes[c]["counts"].get("0,d", 0))
    p.insert(3, ("0,d", k, votes[k]["counts"]["0,d"], F8.representative(by[k], "0,d")))
    return p


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    vmap = LinearSegmentedColormap.from_list(
        "v", ["#eef5fd", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
    vmap.set_over("#1a1a19"); vmap.set_bad("white")
    return plt, vmap


def mat(ax, M, blank_diag=False, **kw):
    M = M.astype(float).copy()
    if blank_diag:
        np.fill_diagonal(M, np.nan)
    im = ax.imshow(M, origin="lower", interpolation="nearest", extent=(.5, N + .5, .5, N + .5), **kw)
    ax.set_xticks([1, 50, 100]); ax.set_yticks([1, 50, 100])
    return im


def order_of(d):
    side = np.array(d["side"])
    return np.concatenate([np.flatnonzero(side == 1), np.flatnonzero(side == -1)]), (side == 1).sum()


def main_figure(which, by, votes, P, M, K8, plt, vmap):
    nc = len(P)
    fig = plt.figure(figsize=(2.75 * nc, 15.0))
    gs = fig.add_gridspec(4, nc, height_ratios=[1.35, 1, 1, 1], hspace=0.45, wspace=0.34,
                          left=0.085, right=0.92, top=0.93, bottom=0.045)
    axm = fig.add_subplot(gs[0, :])
    F8.draw_map(axm, votes, P, plt)
    b = axm.get_position()
    axm.set_position([b.x0, b.y0, b.width * 0.83, b.height])
    axm.set_title(f"(a) Most frequent state over {max(map(len, by.values()))} trials", fontsize=11, loc="left")
    div = dict(cmap="RdBu_r", vmin=-1, vmax=1)
    ims = {}
    for c, (s, (xi, yi), n, d) in enumerate(P):
        v, D, K = M["v_" + key(d)], M["D_" + key(d)], K8[key(d)].astype(float)
        o, cut = order_of(d)
        r = [fig.add_subplot(gs[k, c]) for k in (1, 2, 3)]
        alpha = "any" if yi == 0 else f"{ALPHAS[xi]:g}"
        head = (f"({'bcdefg'[c]}) {{{s}}}, {n}/{len(by[(xi, yi)])} trials\n"
                rf"$\alpha_v$={alpha}, $\varepsilon_v$={EPSS[yi]:g}")
        if which == 9:
            lo, hi = v[OFF].min(), v[OFF].max()
            ims[0] = mat(r[0], v, True, cmap=vmap, vmin=0, vmax=1)
            r[0].set_title(head + f"\nmean v = {v[OFF].mean():.2f}", fontsize=10)
            u = v.T if SENDER else v
            per = np.array([u[i, OFF[i]].mean() for i in range(N)])
            side, x = np.array(d["side"]), np.arange(1, N + 1)
            for q, name in ((1, "larger cluster"), (-1, "smaller cluster")):
                r[1].plot(x[side == q], per[side == q], ".", ms=5,
                          color=CLUSTER_COLOR[0 if q == 1 else 1], label=name)
            pad = max(0.15 * (hi - lo), 0.02 * hi)
            r[1].set_ylim(lo - pad, hi + pad)
            r[1].set_xticks([1, 50, 100]); r[1].ticklabel_format(axis="y", useOffset=False)
            r[1].set_xlabel("sender j" if SENDER else "receiver i")
            mat(r[2], K, True, **div)
            ims[2] = r[2].images[0]
            r[2].set_title("$K_{ij}$ of the same trial", fontsize=9)
            r[0].set_xlabel("j"); r[2].set_xlabel("j")
            if c == 0:
                r[0].set_ylabel("$v_{ij}$ (paper's Fig. 9)\n\ni")
                r[1].set_ylabel("speed of all axons\n" + ("from j" if SENDER else "into i") + " (own scale)")
                r[2].set_ylabel("$K_{ij}$ (Fig. 8)\n\ni")
                r[1].legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(-0.05, 1.0), ncol=2,
                            frameon=False, handletextpad=0, columnspacing=0.6)
        else:
            ims[0] = mat(r[0], D, **div)
            r[0].set_title(head, fontsize=10)
            mat(r[1], K, True, **div)
            strong = OFF & (np.abs(K) > .5) & (np.abs(D) > .5)
            r[1].set_title(f"opposite sign to $D_{{ij}}$: {100 * (np.sign(K) != np.sign(D))[strong].mean():.0f} %", fontsize=9)
            mat(r[2], D[np.ix_(o, o)], **div)
            r[2].axhline(cut + .5, color="k", lw=.8); r[2].axvline(cut + .5, color="k", lw=.8)
            r[2].set_title(f"clusters of {cut} and {N - cut}", fontsize=9)
            r[0].set_xlabel("j"); r[1].set_xlabel("j"); r[2].set_xlabel("j, sorted")
            if c == 0:
                r[0].set_ylabel("functional $D_{ij}$\n(paper's Fig. 10)\n\ni")
                r[1].set_ylabel("structural $K_{ij}$\n(Fig. 8), same trial\n\ni")
                r[2].set_ylabel("$D_{ij}$ sorted by cluster,\nthen ring position\n\ni, sorted")
    end = "j" if SENDER else "i"
    if which == 9:
        fig.colorbar(ims[0], cax=fig.add_axes([0.94, 0.50, 0.011, 0.14]), extend="max",
                     ticks=[0, .5, 1], label="$v_{ij}$ (black: above 1)")
        fig.colorbar(ims[2], cax=fig.add_axes([0.94, 0.05, 0.011, 0.14]), ticks=[-1, 0, 1], label="$K_{ij}$")
        what, name = "Figure 9 (conduction velocities)", "fig9_glial_main.png"
    else:
        fig.colorbar(ims[0], cax=fig.add_axes([0.94, 0.27, 0.011, 0.18]), ticks=[-1, 0, 1], label="$D_{ij}$, $K_{ij}$")
        what, name = "Figure 10 (functional connectivity)", "fig10_glial_main.png"
    fig.suptitle(f"Karimian et al. 2019 {what} with the glial velocity rule\n"
                 rf"$\dot v_{{ij}}=\varepsilon_v(\alpha_v A_{end} - v_{{ij}})$, $v_{{ij}}\geq 0.1$;  "
                 rf"$\omega_i\sim N(1,\,\mathrm{{sd}}={F8.OMEGA_STD:g})$;  averages over the last 100 steps", fontsize=12)
    out = os.path.join(A.outdir, name)
    fig.savefig(out, dpi=140); plt.close(fig); print("saved", out)


def grid_figure(kind, by, votes, M, plt, vmap):
    """Figure S3d / S3e: every grid point, laid out like the map."""
    nx, ny = len(ALPHAS), len(EPSS)
    fig, axes = plt.subplots(ny, nx, figsize=(1.25 * nx + 0.8, 1.36 * ny + 1.4))
    for (xi, yi), r in votes.items():
        ax, s = axes[ny - 1 - yi, xi], F8.top_label(r)
        m = M[f"{kind[0]}_" + key(F8.representative(by[(xi, yi)], s))]
        if kind == "v":
            im = mat(ax, m, True, cmap=vmap, vmin=0, vmax=1)
        else:
            if kind == "D_sorted":
                o, _ = order_of(F8.representative(by[(xi, yi)], s))
                m = m[np.ix_(o, o)]
            im = mat(ax, m, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(STATE_COLOR[s]); sp.set_linewidth(2.5)
        ax.set_title(f"{{{s}}} " + (f"v={m[OFF].mean():.2f}" if kind == "v" else f"{r['counts'][s]}"),
                     fontsize=7, pad=3)
        if xi == 0:
            ax.set_ylabel(f"{EPSS[yi]:.2f}", fontsize=10)
        if yi == 0:
            ax.set_xlabel(f"{ALPHAS[xi]:g}", fontsize=10)
    fig.supxlabel(r"$\alpha_v$  (the paper's range is 0 to 1; 2, 5 and 10 are extra)", fontsize=12)
    fig.supylabel(r"$\varepsilon_v$", fontsize=12)
    what = {"v": "Conduction velocities $v_{ij}$ (i up, j across)",
            "D": "Functional connectivity $D_{ij}$ (i up, j across)",
            "D_sorted": "Functional connectivity $D_{ij}$, oscillators sorted by cluster, then ring position,"}[kind]
    num = "v = mean over all pairs" if kind == "v" else \
        f"number = trials out of {max(map(len, by.values()))} in that state"
    fig.suptitle(f"{what} over the whole grid, glial velocity rule, {F8.DRIVE} activity, frequency sd {F8.OMEGA_STD:g}\n"
                 f"one trial per cell carrying that cell's most frequent state; border = state, {num}", fontsize=11)
    fig.tight_layout(rect=(0.01, 0.01, 0.94, 0.985))
    fig.colorbar(im, cax=fig.add_axes([0.95, 0.4, 0.01, 0.2]), extend="max" if kind == "v" else "neither",
                 label="$v_{ij}$ (black: above 1)" if kind == "v" else "$D_{ij}$")
    out = os.path.join(A.outdir, {"v": "fig9_glial_v_grid.png", "D": "fig10_glial_D_grid.png",
                                  "D_sorted": "fig10_glial_D_sorted_grid.png"}[kind])
    fig.savefig(out, dpi=130); plt.close(fig); print("saved", out)


def summarise(by, M, K8):
    rows, seen = {}, set()
    for ts in by.values():
        for s in {d["label_paper"] for d in ts}:
            d = F8.representative(ts, s)
            if key(d) not in seen:
                seen.add(key(d))
                rows.setdefault(s, []).append(measures(d, M["v_" + key(d)].astype(float),
                                                       M["D_" + key(d)].astype(float), K8[key(d)].astype(float)))
    out = {}
    for s, rs in rows.items():
        out[s] = dict(matrices=len(rs))
        for q in rs[0]:
            x = [r[q] for r in rs if r[q] is not None]
            out[s][q] = ({str(k): x.count(k) for k in sorted(set(x))} if q.endswith("stripes")
                         else dict(median=round(float(np.median(x)), 5), min=round(min(x), 5), max=round(max(x), 5)))
    with open(os.path.join(A.outdir, "v_D_summary_by_state.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    os.makedirs(A.outdir, exist_ok=True)
    by = F8.grouped(F8.load())
    votes = {k: F8.vote([d["label_paper"] for d in ts]) for k, ts in by.items()}
    K8 = dict(np.load(os.path.join(A.fig8, "K_representatives.npz")))
    M = dict(np.load(MATS)) if A.plot else replay_all(by, K8)
    summarise(by, M, K8)
    plt, vmap = style()
    P = picks(by, votes)
    for which in (9, 10):
        main_figure(which, by, votes, P, M, K8, plt, vmap)
    for kind in ("v", "D", "D_sorted"):
        grid_figure(kind, by, votes, M, plt, vmap)
