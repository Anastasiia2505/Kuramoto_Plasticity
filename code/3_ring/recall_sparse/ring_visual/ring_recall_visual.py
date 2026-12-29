r"""
Ring pictures of memory formation and recall: 100 oscillators coloured by phase, three speed rules, all-to-all and small-world (k = 10, p = 0.1).

    python ring_recall_visual.py [stills|gif] [full|k10_p0.1]

Runs, seeds and settings are those of ../run_sparse.py (D = 0.2 while storing, D = 0.10 at recall; glial with alpha_v = 1, unscaled).
One network and one recall are shown, the same for all six cases. It is picked from the 48 x 4 saved recalls (raw/ of the results folder): of those whose
cued alignment is within 0.12 of the 48-network mean in all six cases, the one whose run without a cue is also closest to its mean.
So it is a typical recall, not the best one.
All phases are relative to the rhythm of the cue: phase 0 (red, centre hand to the right) = in step with it.
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import run_sparse as S
from sparse_model import run

N, M, Q = S.N, S.M, S.Q
DR = 0.10
RULES = {"pairwise": "Pairwise\n(Karimian)", "glial": "Glial", "updown": "Up/down\n(myelination /\ndemyelination)"}
NETS = {"full": ("All-to-all coupling", "all_to_all"), "k10_p0.1": ("Small-world coupling (10 links per cell, 10 % rewired)", "small_world")}
T_EARLY = 20                                        # snapshot during learning
DT_OUT = S.DT * S.REC
LATE = S.LATE
PH = 2 * np.pi * np.arange(N) / N
XY = np.c_[np.sin(PH), np.cos(PH)]                  # cell 0 on top, clockwise
INK, MUTE = "#1a1a1a", "#6b6b6b"
V_CAP = 1.0
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})


def pick():
    dev, dev0, means, vals = 0, 0, {}, {}
    for g in NETS:
        f = np.load(os.path.join(S.OUT, "raw", f"sw_{g}.npz"))
        for c in RULES:
            z, p = f[f"z|{g}|{c}|learned|cue|{DR:g}"], f[f"perm|{g}|{c}"]
            a = np.array([z[n][:, p[n][Q:M]].real.mean(1) for n in range(len(z))])      # net x repeat
            means[g, c], vals[g, c] = a.mean(), a
            z0 = f[f"z|{g}|{c}|learned|none|{DR:g}"]
            b = np.array([z0[n][:, p[n][Q:M]].real.mean(1) for n in range(len(z0))])
            dev, dev0 = np.maximum(dev, np.abs(a - a.mean())), np.maximum(dev0, np.abs(b - b.mean()))
    net, rep = np.unravel_index(np.where(dev < 0.12, dev0, 9).argmin(), dev.shape)
    print((dev < 0.12).sum(), 'recalls qualify; largest deviation', dev[net, rep].round(2), 'cued,', dev0[net, rep].round(2), 'without cue')
    return int(net), int(rep), means, {k: float(a[net, rep]) for k, a in vals.items()}


def simulate(gname, cond, net, rep):
    rule, v0, al = S.CONDS[cond]
    r = np.random.default_rng(7000 + net)
    om, perm, th = r.normal(1.0, 0.01, N), r.permutation(N), r.uniform(0, 2 * np.pi, N)
    g = S.make_graph(gname, net)
    F = np.zeros((1, N)); F[0, perm[:M]] = S.F0
    ne = len(g.d)
    st = lambda T: run(g, th, om, np.zeros(ne), np.full(ne, v0), F, S.D_STORE, rule, [True], [T], net, S.EPS_STORE, alpha_v=al)
    o, K, v = st(S.T_STORE)
    _, K1, v1 = st(T_EARLY)
    rec = {c: S.recall(g, rule, om, K, v, perm[:Q] if c == "cue" else [], DR, net, rep) for c in ("cue", "none")}
    return dict(g=g, perm=perm, store=o - np.arange(len(o))[:, None] * DT_OUT, K=K, v=v, K1=K1, v1=v1, st=st, **rec)


def align(ph, s):
    return np.cos(ph[:, s]).mean(1)


def links(ax, r, K, v):
    """links between memory cells: width = |K|, grey = positive and blue = negative K, darkness = conduction speed; two directions averaged"""
    g, ins = r["g"], np.isin(np.arange(N), r["perm"][:M])
    KK, WW, VV = np.zeros((3, N, N))
    KK[g.dst, g.src], WW[g.dst, g.src], VV[g.dst, g.src] = K, np.abs(K), v
    KK, WW, VV = KK + KK.T, (WW + WW.T) / 2, (VV + VV.T) / 2
    i, j = np.nonzero(np.triu(WW > 0.05) & ins[:, None] & ins[None])
    w, s = WW[i, j], np.clip(VV[i, j] / V_CAP, 0, 1)
    col = np.where((KK[i, j] > 0)[:, None], plt.cm.Greys(0.25 + 0.7 * s), plt.cm.Blues(0.35 + 0.6 * s))
    u = np.linspace(0, 1, 24)[:, None]
    seg = []
    for a, b in zip(i, j):                              # curved towards the centre, so that short links are visible too
        A, B = 0.96 * XY[a], 0.96 * XY[b]
        mid = (A + B) / 2
        ctrl = mid * (0.35 if np.linalg.norm(mid) > 0.35 else 0.8)
        seg.append((1 - u) ** 2 * A + 2 * u * (1 - u) * ctrl + u ** 2 * B)
    o = np.argsort(s)
    ax.add_collection(LineCollection([seg[q] for q in o], zorder=1, linewidths=(0.9 if len(g.d) > 5000 else 2.4) * w[o], colors=col[o]))


def ring(ax, ph, perm, driven, arrows=True, size=1.0):
    col = plt.cm.hsv((ph % (2 * np.pi)) / (2 * np.pi))
    non, mem = perm[M:], perm[:M]
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, ec="0.85", lw=1, zorder=0))
    ax.scatter(*XY[non].T, s=16 * size, c=col[non], lw=0, zorder=2)
    ax.scatter(*XY[mem].T, s=80 * size, c=col[mem], edgecolors=INK, linewidths=1.3, zorder=3)
    if len(driven):
        ax.scatter(*(1.2 * XY[driven]).T, s=20 * size, c=INK, marker="D", lw=0, zorder=3)
    ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), aspect="equal")
    ax.axis("off")


def dial(ax, ph, perm):
    """mean phasor of the stored cells that get no cue, and of the unstored cells; full length (dashed circle) = perfect synchrony"""
    ax.add_patch(plt.Circle((0, 0), 0.72, fill=False, ec="0.7", lw=0.9, ls=(0, (4, 3)), zorder=0))
    ax.plot([0, 0.72], [0, 0], color="0.7", lw=0.9, ls=(0, (4, 3)), zorder=0)
    for s, c, w in ((perm[M:], "0.62", 2.2), (perm[Q:M], INK, 3.6)):
        z = 0.72 * np.exp(1j * ph[s]).mean()
        ax.plot([0, z.real], [0, z.imag], color=c, lw=w, solid_capstyle="round", zorder=4)
        ax.plot(z.real, z.imag, "o", ms=2.6 * w, color=c, zorder=4)


def legend(fig, y, extra=()):
    h = [Line2D([], [], marker="o", ls="", ms=10, mfc="0.8", mec=INK, mew=1.3, label="memory cell (30)"),
         Line2D([], [], marker="o", ls="", ms=5, mfc="0.6", mec="none", label="other cell (70)"),
         Line2D([], [], marker="D", ls="", ms=5, mfc=INK, mec="none", label="driven by the rhythm now")] + list(extra)
    fig.legend(handles=h, loc="center left", bbox_to_anchor=(0.12, y), ncol=len(h), frameon=False, fontsize=11, handletextpad=0.5, columnspacing=1.8)


def wheel(fig, box):
    ax = fig.add_axes(box, projection="polar")
    t = np.linspace(0, 2 * np.pi, 181)
    ax.pcolormesh(t, [0.62, 1], ((t[:-1] + t[1:]) / 2)[None], cmap="hsv", vmin=0, vmax=2 * np.pi)
    ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0, 1.15, "0: in step\nwith the rhythm", va="center", ha="left", fontsize=10)
    ax.text(np.pi, 1.15, "half a\ncycle off", va="center", ha="right", fontsize=10)
    ax.text(0, 0, "phase", va="center", ha="center", fontsize=9)


def still(gname, runs, means):
    title, fn = NETS[gname]
    fig = plt.figure(figsize=(20, 12.2))
    gs = fig.add_gridspec(3, 6, width_ratios=[1, 1, 1, 1, 1, 1.25], left=0.085, right=0.985, top=0.80, bottom=0.115, wspace=0.06, hspace=0.10)
    heads = ["1  Before learning", f"2  Learning (t = {T_EARLY})", "3  Memory stored (t = 300)", "4  Phases scrambled", "5  Recalled: 10 of 30 cued", "Uncued memory cells over time"]
    subs = ["no links yet", "30 cells share a rhythm,\nlinks between them grow", "links and speeds are\nnow frozen", "rhythm off,\nlinks kept", "do the other 20\nfollow?", "mean cosine to the cue,\n1 = in step, 0 = chance"]
    for r, c in enumerate(RULES):
        R = runs[c]; p = R["perm"]; unc = p[Q:M]
        a, a0, aN = align(R["cue"], unc), align(R["none"], unc), align(R["cue"], p[M:])
        late = np.flatnonzero(LATE)
        k = late[np.abs(a[late] - a[late].mean()).argmin()]           # a typical moment late in the cue
        i1 = int(T_EARLY / DT_OUT)
        shots = [(R["store"][0], []), (R["store"][i1], p[:M]), (R["store"][-1], p[:M]), (R["cue"][0], []), (R["cue"][k], p[:Q])]
        for q, (ph, drv) in enumerate(shots):
            ax = fig.add_subplot(gs[r, q])
            if q == 1: links(ax, R, R["K1"], R["v1"])
            if q == 2: links(ax, R, R["K"], R["v"])
            ring(ax, ph, p, drv)
            if q > 2: dial(ax, ph, p)
            if r == 0:
                b = ax.get_position(); x = (b.x0 + b.x1) / 2
                fig.text(x, 0.856, heads[q], ha="center", fontsize=13, fontweight="bold")
                fig.text(x, 0.848, subs[q], ha="center", va="top", fontsize=11, color=MUTE)
            if q == 0:
                fig.text(0.012, (ax.get_position().y0 + ax.get_position().y1) / 2, RULES[c], va="center", fontsize=14, fontweight="bold")
        b = gs[r, 5].get_position(fig)
        ax = fig.add_axes([b.x0 + 0.03, b.y0 + 0.035, b.width - 0.03, b.height - 0.055])
        t = S.T - 60
        ax.axvspan(0, 80, color="0.94", lw=0)
        ax.axhline(0, color="0.8", lw=0.8)
        w = np.ones(25) / 25; sm = lambda x: np.convolve(np.pad(x, 12, mode="edge"), w, "valid")
        ax.plot(t, sm(aN), color="0.62", lw=1.6, label="other cells, cue on")
        ax.plot(t, sm(a0), color="#2a78d6", lw=2, ls=(0, (4, 2)), label="memory cells, no cue given")
        ax.plot(t, sm(a), color=INK, lw=2.4, label="memory cells, cue on")
        ax.plot(t[k], sm(a)[k], "o", ms=8, color=INK, mec="w", mew=1.5)
        ax.set(xlim=(-60, 80), ylim=(-1, 1.05), yticks=[-1, 0, 1], xticks=[-60, 0, 40, 80])
        ax.text(2, 0.97, "cue", fontsize=10, color=MUTE, va="top")
        ax.text(79, -0.96, f"late mean {a[LATE].mean():.2f}  (48 networks: {means[gname, c]:.2f})", ha="right", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        if r == 0:
            x = ax.get_position(); x = (x.x0 + x.x1) / 2
            fig.text(x, 0.856, heads[5], ha="center", fontsize=13, fontweight="bold")
            fig.text(x, 0.848, subs[5], ha="center", va="top", fontsize=11, color=MUTE)
        if r == 2:
            ax.set_xlabel("time since the cue starts")
            ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), frameon=False, fontsize=10, ncol=1, labelspacing=0.25)
        else:
            ax.set_xticklabels([])
    fig.text(0.012, 0.955, f"Forming and recalling a memory on the ring: {title}", fontsize=18, fontweight="bold")
    fig.text(0.012, 0.93, "100 oscillators coloured by phase. The same network, memory cells and noise are used for each speed rule. A typical recall is shown, not the best one.", fontsize=12, color=MUTE)
    legend(fig, 0.077, [Line2D([], [], color=INK, lw=3.6, label="mean of the 20 uncued memory cells"), Line2D([], [], color="0.62", lw=2.2, label="mean of the other cells")])
    fig.text(0.125, 0.043, "Centre hands (4, 5): direction = mean phase, right = in step with the cue; reaching the dashed circle = perfect synchrony.", fontsize=11, color=MUTE)
    fig.text(0.125, 0.020, "Lines (2, 3): links between memory cells. Thicker = stronger, darker = faster conduction; grey = positive coupling, blue = negative (links whose delay is near half a cycle).", fontsize=11, color=MUTE)
    wheel(fig, [0.845, 0.895, 0.06, 0.098])
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(S.OUT, "ring_visual", f"ring_recall_{fn}.{e}"), dpi=130, facecolor="w")
    plt.close(fig)


def gif(gname, runs):
    from PIL import Image
    title, fn = NETS[gname]
    ts = [0, 2, 4, 6, 8, 10, 15, 20, 30, 40, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 299.8]
    KV = {(c, t): runs[c]["st"](t)[1:] for c in RULES for t in ts if t > 0}
    seq = [("store", t) for t in ts] + [("rec", t) for t in np.arange(0, 60, 4)] + [("rec", t) for t in np.arange(60, 140, 2)]
    # one fixed palette for all frames, so that phase colours are not shifted by the GIF compression
    u = lambda n: np.linspace(0, 1, n)
    rgb = np.r_[plt.cm.hsv(u(144))[:, :3], np.repeat(u(64)[:, None], 3, 1), plt.cm.Blues(u(48))[:, :3]]
    pal = Image.new("P", (1, 1)); pal.putpalette((rgb * 255).round().astype(np.uint8).ravel().tolist())
    ims, dur = [], []
    for kind, t in seq:
        fig, axs = plt.subplots(1, 3, figsize=(13.2, 5.9), dpi=95)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.10, wspace=0.03)
        i = int(round(t / DT_OUT))
        for ax, c in zip(axs, RULES):
            R = runs[c]; p = R["perm"]
            if kind == "store":
                if t > 0: links(ax, R, *KV[c, t])
                ring(ax, R["store"][i], p, p[:M] if t > 0 else [], size=1.3)
            else:
                ring(ax, R["cue"][i], p, p[:Q] if t >= 60 else [], size=1.3)
                dial(ax, R["cue"][i], p)
            ax.set_title(RULES[c].replace("\n", " ").replace(" / dem", "/dem"), fontsize=13, fontweight="bold", y=0.97)
        head = (f"FORMATION   t = {t:.0f}: 30 memory cells share a rhythm, their links grow" if kind == "store" else
                f"SCRAMBLED   t = {t:.0f}: rhythm off, links frozen" if t < 60 else
                f"RECALL   t = {t:.0f}: 10 of the 30 are cued, do the other 20 follow?")
        fig.text(0.015, 0.935, head, fontsize=16, fontweight="bold")
        fig.text(0.015, 0.885, title, fontsize=12, color=MUTE)
        legend(fig, 0.065, [Line2D([], [], color=INK, lw=3.6, label="mean of uncued memory cells")] if kind == "rec" else [])
        fig.text(0.125, 0.018, "Colour = phase, red = in step with the rhythm" + ("; centre hand to the right = in step" if kind == "rec" else "; lines: thickness = coupling, darkness = speed, blue = negative"), fontsize=11, color=MUTE)
        fig.canvas.draw()
        ims.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()).quantize(palette=pal, dither=Image.Dither.NONE))
        dur.append(1500 if t in (0, 299.8, 138) else 220 if kind == "store" else 200)
        plt.close(fig)
    ims[0].save(os.path.join(S.OUT, "ring_visual", f"ring_recall_{fn}.gif"), save_all=True, append_images=ims[1:], duration=dur, loop=0, optimize=False)


if __name__ == "__main__":
    net, rep, means, saved = pick()
    print("network", net, "recall", rep)
    for g in [x for x in NETS if x in sys.argv] or NETS:
        runs = {c: simulate(g, c, net, rep) for c in RULES}
        for c, R in runs.items():
            p, gr = R["perm"], R["g"]
            ins = np.isin(np.arange(N), p[:M]); AA = ins[gr.dst] & ins[gr.src]
            f = lambda k: align(R[k], p[Q:M])[LATE].mean()
            print(f"{g:9s}{c:9s} alignment {f('cue'):.3f} saved {saved[g, c]:.3f} mean {means[g, c]:.3f} | no cue {f('none'):.2f} | others {align(R['cue'], p[M:])[LATE].mean():.2f}"
                  f" | K stored {R['K'][AA].mean():.2f} rest {np.abs(R['K'][~AA]).mean():.2f} | v stored {R['v'][AA].mean():.2f} rest {R['v'][~AA].mean():.2f} | K at {T_EARLY}: {R['K1'][AA].mean():.2f}")
        if "gif" in sys.argv[1:]:
            gif(g, runs)
        else:
            still(g, runs, means)
