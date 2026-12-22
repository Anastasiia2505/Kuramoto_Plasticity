"""
Figures 9 and 10 of Karimian et al. 2019 (arXiv 1902.06272) with the velocity rule
replaced by the myelination/demyelination (up/down) rule. No new simulations: reads the
Figure 8 runs in results/3_ring/figure8_myelin_updown/results_sd0.01_vmax1 (and vmax0.5, vmax5 for
the statistics only).

  Fig. 9   conduction velocities v_ij, mean of the last 100 steps
  Fig. 10  functional connectivity D_ij = <cos(theta_i - theta_j)>, last 100 steps (Eq. 8)

Row i = receiving oscillator, column j = sending oscillator, as in the Figure 8 plots.
Under this rule v_ij = v_i for every j, so the stored vector v is the whole matrix.
D_ij is computed from the stored mean phase offsets; check_against_rerun.py shows this
differs from the exact time average by less than 0.002.

  python Ring_figure9_10_plots.py
-> fig9_states.png, fig9_velocity_atlas.png, fig10_states.png, fig10_D_atlas.png, summary.json
"""
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "..", "..", "results", "3_ring")
OUT = os.path.join(RESULTS, "figure9_10_myelin_updown")
FIG8 = os.path.join(RESULTS, "figure8_myelin_updown")
sys.path.insert(0, os.path.join(HERE, "..", "figure8_myelin_updown"))
sys.argv = [sys.argv[0], FIG8, "results_sd0.01"]       # read by Ring_figure8_plots on import
import matplotlib.pyplot as plt
import numpy as np
import Ring_figure8_plots as f8
from Ring_figure8_plots import COLORS, DOTS, EPS, N, RHO, name

VM = "1"
STATES = ["erratic", "1.5,d", "1,d", "0.5,d", "0,d", "0,s"]     # slowest to fastest
EXT = dict(origin="lower", interpolation="nearest", extent=(.5, N + .5, .5, N + .5))
VKW = dict(cmap="viridis", vmin=0, vmax=1, **EXT)
DKW = dict(cmap="RdBu_r", vmin=-1, vmax=1, **EXT)


def matrix(vm, ri, ei, lab):
    m = np.load(os.path.join(FIG8, f"results_sd0.01_vmax{vm}", "matrices",
                             f"r{ri:02d}_e{ei}_{lab.replace(',', '')}.npz"))
    o = m["offsets"]
    return dict(K=m["K"], v=m["v"].astype(float), off=o, D=np.cos(o[:, None] - o[None, :]),
                trial=int(m["trial"]), lab=lab, ri=ri, ei=ei)


def pick(by):
    """Per state: the cell where the largest share of trials has it (ties: v changing,
    then eps_v nearest 0.06, then smallest rho). Trial = first one with that label."""
    out = []
    for lab in STATES:
        def key(c):
            n = sum(d["label_paper"] == lab for d in by[c])
            return (-n / len(by[c]), c[1] == 0, abs(c[1] - 4), c[0])
        ri, ei = min(by, key=key)
        s = matrix(VM, ri, ei, lab)
        s.update(n=sum(d["label_paper"] == lab for d in by[(ri, ei)]), tot=len(by[(ri, ei)]))
        out.append(s)
    return out


def modal(by, ri, ei):
    ri = ri if ei else 0
    ts = by[(ri, ei)]
    lab, n = Counter(d["label_paper"] for d in ts).most_common(1)[0]
    s = matrix(VM, ri, ei, lab)
    s.update(n=n, tot=len(ts))
    return s


def abs_by_offset(M):
    return f8.abs_by_offset(M)


def zero_bands(D, thr=0.35):
    """Number of runs of ring offsets h where mean |D(i, i+h)| < thr Smoothed over 5
    offsets. An offset h wraps around the matrix edge and shows up as two bands, one on
    each side of the diagonal, so the paper's 4m bands correspond to a count of 2m here."""
    y = np.convolve(np.pad(abs_by_offset(D), 2, mode="edge"), np.ones(5) / 5, "valid")
    b = (y < thr).astype(int)
    return int(b[0] + (np.diff(b) == 1).sum())


def minority_side(off):
    axis = np.angle(np.mean(np.exp(2j * off))) / 2
    side = np.cos(off - axis) >= 0
    return ~side if side.sum() > N / 2 else side


def head(ax, k, s):
    rho = "any" if s["ei"] == 0 else f"{RHO[s['ri']]:g}"
    ax.set_title(f"({'bcdefg'[k]}) {name(s['lab'])}, {s['n']}/{s['tot']} trials\n"
                 f"ρ={rho}, ε_v={EPS[s['ei']]:g}, mean v={s['v'].mean():.2f}", fontsize=10.5)
    for sp in ax.spines.values():
        sp.set(color=COLORS[s["lab"]], lw=3)


def map_row(fig, gs, by, S, second):
    g = gs.subgridspec(1, 2, wspace=.35)
    ax = fig.add_subplot(g[0])
    used = f8.draw_map(ax, VM, by, [("bcdefg"[k], VM, s["ri"], s["ei"]) for k, s in enumerate(S)])
    ax.set_title("(a) State map, v_max = 1 (dot = frequent second state)", fontsize=11)
    ax.legend(handles=[plt.Line2D([], [], marker="s", ls="", ms=9, color=COLORS[k], label=name(k))
                       for k in COLORS if k in used], loc="upper left", bbox_to_anchor=(1.0, 1.02),
              fontsize=9, frameon=False)
    a2 = fig.add_subplot(g[1])
    Z = np.array([[second(by[(ri, ei) if ei else (0, 0)]) for ri in range(len(RHO))]
                  for ei in range(len(EPS))])
    return a2, Z


def heat(ax, Z, title, label, **kw):
    im = ax.imshow(Z, origin="lower", aspect="auto", **kw)
    mid = im.norm(Z)
    for (y, x), z in np.ndenumerate(Z):
        rgb = im.cmap(mid[y, x])[:3]
        ax.text(x, y, f"{z + 0.:.2f}".replace("-0.00", "0.00"), ha="center", va="center", fontsize=8,
                color="k" if np.dot(rgb, (.3, .59, .11)) > .5 else "w")
    ax.set_xticks(range(len(RHO)), [f"{r:g}" for r in RHO])
    ax.set_yticks(range(len(EPS)), [f"{e:.2f}" for e in EPS])
    ax.set_xlabel(r"$\rho=\varepsilon_{up}/\varepsilon_{down}$")
    ax.set_ylabel(r"$\varepsilon_v=\varepsilon_{down}$")
    ax.set_title(title, fontsize=11)
    ax.figure.colorbar(im, ax=ax, pad=.02).set_label(label)


def fig9(by, S):
    fig = plt.figure(figsize=(18.5, 14.5))
    gs = fig.add_gridspec(4, 6, height_ratios=[1.35, 1, 1, .7], hspace=.42, wspace=.42,
                          left=.05, right=.92, top=.92, bottom=.05)
    ax, Z = map_row(fig, gs[0, :], by, S, lambda ts: np.mean([d["v_mean"] for d in ts]))
    heat(ax, Z, "Mean final speed, all 50 trials", "v (ring length = 1)", cmap="viridis", vmin=0, vmax=1)
    for k, s in enumerate(S):
        a, b, c = (fig.add_subplot(gs[r, k]) for r in (1, 2, 3))
        V = np.repeat(s["v"][:, None], N, 1)
        im = a.imshow(V, **VKW)
        head(a, k, s)
        dv = 1000 * (V - V.mean())
        # below 0.001 a difference is not worth a full-range colour scale
        lim = max(1.0, float(np.percentile(np.abs(dv), 98)))
        im2 = b.imshow(dv, cmap="PuOr_r", vmin=-lim, vmax=lim, **EXT)
        cb = fig.colorbar(im2, ax=b, fraction=.046, pad=.03)
        cb.set_ticks([-lim, 0, lim], labels=[f"{-lim:.1f}", "0", f"{lim:.1f}"])
        cb.ax.tick_params(labelsize=8)
        c.plot(np.arange(1, N + 1), s["v"], ".", ms=4, color=DOTS[s["lab"]])
        c.set_ylim(0, 1)
        c.set_xlim(.5, N + .5)
        c.set_title(f"min {s['v'].min():.3f}, max {s['v'].max():.3f}", fontsize=9.5)
        for q in (a, b):
            q.set_xlabel("sender j")
            q.set_xticks([1, 50, 100])
            q.set_yticks([1, 50, 100])
        c.set_xlabel("receiver i")
        if k == 0:
            a.set_ylabel("v_ij on the paper's 0 to 1 scale\nreceiver i")
            b.set_ylabel("(v_ij − mean) × 1000\nreceiver i")
            c.set_ylabel("speed v_i into oscillator i")
    y = gs[1, 0].get_position(fig)
    fig.colorbar(im, cax=fig.add_axes([.935, y.y0, .01, y.height])).set_label("v_ij (mean of last 100 steps)")
    fig.suptitle("Figure 9 with the myelination/demyelination rule: final conduction velocities "
                 "(v_max = 1, ω sd 0.01)", fontsize=15, y=.975)
    save(fig, "fig9_states.png")


def fig10(by, S):
    fig = plt.figure(figsize=(18.5, 20))
    gs = fig.add_gridspec(5, 6, height_ratios=[1.35, 1, 1, 1, .7], hspace=.4, wspace=.3,
                          left=.05, right=.92, top=.94, bottom=.04)

    def in_phase(ts):
        o = np.array([d["offsets"] for d in ts])
        z = np.abs(np.exp(1j * o).sum(1)) ** 2          # sum of D over all pairs incl. i = j
        return float(np.mean((z - N) / (N * (N - 1))))
    ax, Z = map_row(fig, gs[0, :], by, S, in_phase)
    heat(ax, Z, "Mean D_ij over all pairs, all 50 trials (1 = one in-phase cluster)", "mean D_ij",
         cmap="Blues", vmin=0, vmax=1)
    for k, s in enumerate(S):
        o = np.argsort(np.mod(s["off"] - s["off"][minority_side(s["off"])].mean() + np.pi / 2,
                              2 * np.pi), kind="stable")
        a, b, c, d = (fig.add_subplot(gs[r, k]) for r in range(1, 5))
        im = a.imshow(s["D"], **DKW)
        head(a, k, s)
        b.imshow(s["D"][np.ix_(o, o)], **DKW)
        c.imshow(s["K"][np.ix_(o, o)], **DKW)
        d.plot(range(1, N), abs_by_offset(s["D"]), color="#1f5fa8", lw=1.8, label="|D_ij|")
        d.plot(range(1, N), abs_by_offset(s["K"]), color="#c0561a", lw=1.4, ls="--", label="|K_ij|")
        d.set_ylim(0, 1.05)
        d.set_xlabel("ring offset (i − j) mod 100")
        a.set_xlabel("oscillator j")
        b.set_xlabel("j, sorted by phase")
        c.set_xlabel("j, sorted by phase")
        if k == 0:
            a.set_ylabel("D_ij in ring order\noscillator i")
            b.set_ylabel("same D_ij, sorted by phase\ni, sorted by phase")
            c.set_ylabel("K_ij (Figure 8), same order\ni, sorted by phase")
            d.set_ylabel("mean over pairs")
            d.legend(fontsize=8.5, loc="lower left", framealpha=.9)
    y1, y0 = gs[1, 0].get_position(fig).y1, gs[3, 0].get_position(fig).y0
    fig.colorbar(im, cax=fig.add_axes([.935, y0, .01, y1 - y0])).set_label("D_ij, K_ij (last 100 steps)")
    fig.suptitle("Figure 10 with the myelination/demyelination rule: functional connectivity "
                 "D_ij = ⟨cos(θ_i − θ_j)⟩ (v_max = 1, ω sd 0.01)", fontsize=15, y=.975)
    save(fig, "fig10_states.png")


def atlas(by, which):
    rows, cols = len(EPS), len(RHO)
    fig, axs = plt.subplots(rows, cols, figsize=(2 * cols, 2.35 * rows))
    fig.subplots_adjust(left=.05, right=.93, top=.91, bottom=.03, wspace=.1, hspace=.38)
    for ei in range(rows):
        for ri in range(cols):
            ax = axs[rows - 1 - ei, ri]
            if ei == 0 and ri:
                ax.axis("off")
                continue
            s = modal(by, ri, ei)
            if which == "D":
                im = ax.imshow(s["D"], **DKW)
            else:
                im = ax.imshow(np.repeat(s["v"][:, None], N, 1), **VKW)
            for sp in ax.spines.values():
                sp.set(color=COLORS[s["lab"]], lw=3)
            ax.set_xticks([]); ax.set_yticks([])
            extra = (f"v {s['v'].min():.3f}–{s['v'].max():.3f}" if which == "v"
                     else f"mean v {s['v'].mean():.2f}")
            ax.set_title(f"{name(s['lab'])} {s['n']}/{s['tot']}\n{extra}", fontsize=9)
            if ri == 0:
                ax.set_ylabel(f"ε_v = {EPS[ei]:g}", fontsize=12)
            if ei == rows - 1:
                ax.annotate(f"ρ = {RHO[ri]:g}", (.5, 1.32), xycoords="axes fraction",
                            ha="center", fontsize=12, weight="bold")
    p = axs[-1, 2].get_position()
    fig.text(p.x0, (p.y0 + p.y1) / 2,
             "Bottom row: ε_v = 0, speeds frozen at 0.14, so ρ does not matter. Frame color = state. Matrix = first trial with\n"
             "the cell's most common label; n/50 = trials sharing it. Row i = receiver, column j = sender, index 1 at bottom left.",
             fontsize=12, va="center")
    lab = "D_ij" if which == "D" else "v_ij"
    fig.colorbar(im, cax=fig.add_axes([.945, .3, .01, .4])).set_label(f"{lab} (last 100 steps)", fontsize=12)
    what = "Figure 10 in every cell: functional connectivity D_ij" if which == "D" else \
           "Figure 9 in every cell: conduction velocity v_ij"
    fig.suptitle(what + ", myelination/demyelination rule, v_max = 1, ω sd 0.01", fontsize=16, y=.985)
    save(fig, "fig10_D_atlas.png" if which == "D" else "fig9_velocity_atlas.png", 100)


def save(fig, fn, dpi=120):
    fig.savefig(os.path.join(OUT, fn), dpi=dpi)
    plt.close(fig)
    print("saved", fn)


def summary():
    """Statistics per state. 'trials' = all trials; 'matrices' = stored example matrices
    (first trial per state and cell), where K and the individual speeds are available."""
    off_diag = ~np.eye(N, dtype=bool)
    h = np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
    dist = np.minimum(h, N - h) / N
    om = {}
    p = os.path.join(OUT, "rerun_check.json")
    if os.path.exists(p):
        om = {t["file"]: t["Omega"] for t in json.load(open(p))["trials"]}
    res = {}
    for vm in f8.VMAXES:
        by = f8.load(vm)
        g = {}
        for ts in by.values():
            for d in ts:
                o = np.array(d["offsets"])
                D = np.cos(o[:, None] - o[None, :])[off_diag]
                g.setdefault(d["label_paper"], []).append(
                    (d["v_mean"], D.mean(), (D > .5).mean(), (D < -.5).mean(), minority_side(o).sum()))
        res[vm] = {}
        for lab, t in g.items():
            t = np.array(t)
            res[vm][lab] = dict(trials=len(t), **{k: round(float(x), 3) for k, x in zip(
                ("v_mean", "D_mean", "D_frac_above_0.5", "D_frac_below_-0.5", "minority_cluster_size"),
                np.median(t, 0))}, minority_cluster_size_min=int(t[:, 4].min()))
        h = {}
        md = os.path.join(FIG8, f"results_sd0.01_vmax{vm}", "matrices")
        for f in sorted(os.listdir(md)):
            m = np.load(os.path.join(md, f))
            K, v, o = m["K"], m["v"].astype(float), m["offsets"]
            D = np.cos(o[:, None] - o[None, :])
            mi = minority_side(o)
            same = (mi[:, None] == mi[None, :]) & off_diag
            V = np.repeat(v[:, None], N, 1)
            sync = (D > .5) & off_diag
            row = [v.max() - v.min(), V[same].mean() / V[~same & off_diag].mean() if mi.any() else np.nan,
                   np.corrcoef(K[off_diag], D[off_diag])[0, 1], (K[sync] < 0).mean(), zero_bands(D),
                   np.nan]
            if vm == "1" and f in om:           # K a locked state should reach, from delays alone
                pred = np.cos(o[:, None] - o[None, :] + om[f] * dist / v[:, None])
                row[5] = np.corrcoef(K[off_diag], pred[off_diag])[0, 1]
            h.setdefault(str(m["label"]), []).append(row)
        for lab, t in h.items():
            t = np.array(t)
            res[vm][lab]["matrices"] = dict(
                n=len(t), v_spread_median=round(float(np.median(t[:, 0])), 5),
                v_spread_max=round(float(t[:, 0].max()), 5),
                v_within_over_between=round(float(np.nanmedian(t[:, 1])), 4),
                corr_K_D=round(float(np.median(t[:, 2])), 3),
                in_phase_pairs_with_negative_K=round(float(np.median(t[:, 3])), 3),
                D_zero_bands={str(int(a)): int(b) for a, b in sorted(Counter(t[:, 4]).items())})
            if not np.isnan(t[:, 5]).all():
                res[vm][lab]["matrices"]["corr_K_delay_prediction"] = round(float(np.nanmedian(t[:, 5])), 3)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(dict(note=summary.__doc__.replace("\n    ", " "), v_max=res), f, indent=1)
    for vm in res:
        for lab, r in sorted(res[vm].items(), key=lambda x: -x[1]["trials"]):
            print(vm, lab, r)


if __name__ == "__main__":
    by = f8.load(VM)
    S = pick(by)
    summary()
    fig9(by, S)
    fig10(by, S)
    atlas(by, "v")
    atlas(by, "D")
