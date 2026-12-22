"""
Phase-offset profiles for the myelination/demyelination Figure 7 run
(Ring_figure7_myelin_updown.py). No new simulations: reads trials.jsonl.

Outputs (in outdir):
  profile_atlas_<r2>.png    profiles laid out on the SAME grid as the state map
                            (rows = eps_v, columns = rho), so each panel sits where
                            its cell sits on the map.
  profile_points_<r2>.png   the 12 points used for the pairwise-rule Fig. 7 profile
                            figure, for side-by-side comparison with
                            ../figure7/results_50trials/fig7_profile_points_*.png
  velocity_map.png          mean final v and transit time T = L/v on the grid.

In every profile panel: large dots = a representative trial carrying the
point's majority label, small gray dots = 5 other trials (seed spread),
title = label counts over all trials and the final mean speed v (T = L/v).

Usage: python Ring_figure7_myelin_updown_profiles.py [outdir] [complex|paper]
"""
import os
import sys
import json
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "fig7_myelin_updown_out"
R2_MODE = sys.argv[2] if len(sys.argv) > 2 else "paper"
KEY = "label_complex" if R2_MODE == "complex" else "label_paper"

ATLAS_RHO = [0.0, 0.14, 0.5, 1.0, 2.0, 4.0, 10.0]
ATLAS_EPS = [0.10, 0.06, 0.02, 0.01]
if os.environ.get("FULL_ATLAS") == "1":     # every cell of the state map
    ATLAS_RHO = [0.0, 0.14, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
    ATLAS_EPS = [0.10, 0.08, 0.06, 0.04, 0.02, 0.01]
V_MIN = float(os.environ.get("V_MIN", "0.02"))
V_MAX = float(os.environ.get("V_MAX", "0.5"))
POINTS = [
    (0.0, 0.00), (0.0, 0.06), (0.14, 0.06), (0.5, 0.06),
    (1.0, 0.06), (2.0, 0.06), (3.0, 0.06), (4.0, 0.06),
    (5.0, 0.02), (5.0, 0.06), (8.0, 0.06), (10.0, 0.10),
]
COLORS = {"0,s": "#3b4fa0", "0,d": "#e02020", "1,d": "#c9b800", "1.5,d": "#5e9e1f",
          "1,s": "#ff9f1c", "0.5,d": "#e0559a", "0.5,s": "#4a90c2", "erratic": "#555555"}


def load():
    trials = [json.loads(l) for l in open(os.path.join(OUTDIR, "trials.jsonl")) if l.strip()]
    by = {}
    for d in trials:
        by.setdefault((round(d["alpha_v"], 3), round(d["eps_v"], 3)), []).append(d)
    return by


def panel(ax, by, rho, eps, rng, small=False):
    key = (rho, eps) if eps > 0 else (0.0, 0.0)
    ts = sorted(by.get(key, []), key=lambda d: d["trial"])
    if not ts:
        ax.set_title(f"ρ={rho}, ε_v={eps}: no data", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
        return
    cnt = Counter(d[KEY] for d in ts)
    maj = cnt.most_common(1)[0][0]
    rep = next(d for d in ts if d[KEY] == maj)
    others = [d for d in ts if d is not rep]
    x = np.arange(1, len(rep["abs_dphi"]) + 1)
    for d in rng.choice(others, size=min(5, len(others)), replace=False):
        ax.plot(x, d["abs_dphi"], ".", ms=1.8, color="0.75")
    ax.plot(x, rep["abs_dphi"], ".", ms=3.5, color=COLORS.get(maj, "#000"))
    # minority state held by >= 20 % of trials: overlay one of its trials too
    if len(cnt) > 1:
        sec, nsec = cnt.most_common(2)[1]
        if nsec >= 0.2 * len(ts):
            alt = next(d for d in ts if d[KEY] == sec)
            ax.plot(x, alt["abs_dphi"], "x", ms=2.2, mew=0.6, color=COLORS.get(sec, "#000"))
    ax.set_ylim(-0.15, np.pi + 0.15)
    ax.set_yticks([0, np.pi / 2, np.pi], ["0", "π/2", "π"], fontsize=6)
    ax.tick_params(axis="x", labelsize=6)
    v = np.mean([d["v_mean"] for d in ts])
    top = ", ".join(f"{{{k}}} {c}" for k, c in cnt.most_common(2))
    lab = "erratic" if maj == "erratic" else f"{{{maj}}}"
    ax.set_title(f"ρ={rho}, ε_v={eps}: {lab}\n{top} | v={v:.3f}, T={1/v:.1f}",
                 fontsize=6.3 if small else 7.5, color=COLORS.get(maj, "#000"))


def atlas(by):
    rng = np.random.default_rng(0)
    rows, cols = len(ATLAS_EPS) + 1, len(ATLAS_RHO)
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.75 * rows), squeeze=False)
    for r, e in enumerate(ATLAS_EPS):
        for c, a in enumerate(ATLAS_RHO):
            panel(axes[r, c], by, a, e, rng, small=True)
    panel(axes[-1, 0], by, 0.0, 0.0, rng, small=True)
    for ax in axes[-1, 1:]:
        ax.axis("off")
    fig.text(0.2, 0.1, "bottom row: ε_v = 0 (v frozen at v0 = 0.14, identical for every ρ)\n"
                     "x axis in each panel: oscillator index i;  y: |Δφ₁,ᵢ| averaged over the last 100 steps\n"
                     "colored dots: representative trial with the majority label; gray: 5 other seeds;\n"
                     "colored crosses: one trial of the runner-up label when it holds >= 20 % of trials",
             fontsize=9, va="center")
    for r, e in enumerate(ATLAS_EPS):
        axes[r, 0].set_ylabel(f"ε_v={e}\n|Δφ₁,ᵢ|", fontsize=8)
    axes[-1, 0].set_ylabel("ε_v=0\n|Δφ₁,ᵢ|", fontsize=8)
    fig.suptitle("Phase-offset profiles on the Fig. 7 grid, myelination/demyelination rule "
                 f"(columns ρ = ε_up/ε_down, rows ε_v = ε_down; labels r2 = {R2_MODE})", fontsize=10)
    plt.tight_layout()
    out = os.path.join(OUTDIR, f"profile_atlas_{R2_MODE}.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def points(by):
    rng = np.random.default_rng(0)
    cols = 4
    rows = int(np.ceil(len(POINTS) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.9 * rows), squeeze=False)
    for ax, (a, e) in zip(axes.flat, POINTS):
        panel(ax, by, a, e, rng)
        ax.set_xlabel("oscillator index", fontsize=7)
    axes[0, 0].set_ylabel("|Δφ₁,ᵢ|")
    fig.suptitle("Profile points (same points as the pairwise-rule Fig. 7 figure), "
                 f"myelination/demyelination rule, r2 = {R2_MODE}", fontsize=10)
    plt.tight_layout()
    out = os.path.join(OUTDIR, f"profile_points_{R2_MODE}.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def velocity_map(by):
    rhos = sorted({k[0] for k in by})
    epss = sorted({k[1] for k in by})
    V = np.full((len(epss), len(rhos)), np.nan)
    for (a, e), ts in by.items():
        if e == 0:
            V[0, :] = np.mean([d["v_mean"] for d in ts])
        else:
            V[epss.index(e), rhos.index(a)] = np.mean([d["v_mean"] for d in ts])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    from matplotlib.colors import LogNorm
    im = ax.imshow(V, origin="lower", cmap="viridis", aspect="auto",
                   norm=LogNorm(vmin=V_MIN, vmax=V_MAX))
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            if np.isfinite(V[i, j]):
                ax.text(j, i, f"{1 / V[i, j]:.1f}", ha="center", va="center", fontsize=7,
                        color="w" if V[i, j] < (V_MIN * V_MAX) ** 0.5 else "k")
    ax.set_xticks(range(len(rhos)), [str(r) for r in rhos])
    ax.set_yticks(range(len(epss)), [f"{e:.2f}" for e in epss])
    ax.set_xlabel("ρ = ε_up/ε_down")
    ax.set_ylabel("ε_v = ε_down")
    plt.colorbar(im, ax=ax, label="mean final v (L = 1 units)")
    ax.set_title(f"Final mean conduction speed (v in [{V_MIN}, {V_MAX}]); numbers = transit time T = L/v "
                 "(Karimian v0 = 0.14, T ≈ 7)", fontsize=9)
    plt.tight_layout()
    out = os.path.join(OUTDIR, "velocity_map.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    by = load()
    atlas(by)
    points(by)
    velocity_map(by)
