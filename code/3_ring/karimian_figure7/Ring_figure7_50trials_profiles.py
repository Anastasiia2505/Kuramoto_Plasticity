"""
Phase-offset profile points for the 50-trial Figure 7 run
(Ring_figure7_50trials.py). No new simulations: it reads the saved
trials.jsonl, where every trial stored |dphi_1,i| averaged over the last
100 steps (the quantity in the paper's Fig. 7b-e).

For each chosen (alpha_v, eps_v) point it draws one panel:
  - large dots: a representative trial carrying the point's majority label
  - small gray dots: up to 5 other trials, to show the spread between seeds
  - title: the label counts over all 50 trials

Usage: python Ring_figure7_50trials_profiles.py [outdir] [complex|paper]
"""
import os
import sys
import json
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "fig7_50trials_out"
R2_MODE = sys.argv[2] if len(sys.argv) > 2 else "complex"
KEY = "label_complex" if R2_MODE == "complex" else "label_paper"

# Paper panels: (b) {1,d} at eps_v=0, (c) {1.5,d} at alpha_v=0,
# (d) {0,s} at large alpha_v, (e) {0,d} at alpha_v ~5, eps_v ~0.02,
# plus the erratic column (alpha_v=0.14) and the paper's red band (alpha_v 1-4).
POINTS = [
    (0.0, 0.00), (0.0, 0.06), (0.14, 0.06), (0.5, 0.06),
    (1.0, 0.06), (2.0, 0.06), (3.0, 0.06), (4.0, 0.06),
    (5.0, 0.02), (5.0, 0.06), (8.0, 0.06), (10.0, 0.10),
]


def main():
    trials = [json.loads(l) for l in open(os.path.join(OUTDIR, "trials.jsonl")) if l.strip()]
    by = {}
    for d in trials:
        by.setdefault((round(d["alpha_v"], 3), round(d["eps_v"], 3)), []).append(d)
    n = len(POINTS)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.9 * rows), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (a, e) in zip(axes.flat, POINTS):
        key = (a, e) if e > 0 else (0.0, 0.0)
        ts = sorted(by.get(key, []), key=lambda d: d["trial"])
        if not ts:
            ax.set_title(f"a_v={a}, e_v={e}: no data", fontsize=8)
            continue
        cnt = Counter(d[KEY] for d in ts)
        maj = cnt.most_common(1)[0][0]
        rep = next(d for d in ts if d[KEY] == maj)
        others = [d for d in ts if d is not rep]
        for d in rng.choice(others, size=min(5, len(others)), replace=False):
            ax.plot(np.arange(1, len(d["abs_dphi"]) + 1), d["abs_dphi"], ".",
                    ms=2, color="0.7")
        ax.plot(np.arange(1, len(rep["abs_dphi"]) + 1), rep["abs_dphi"], ".",
                ms=4, color="#2b3a8c")
        ax.set_ylim(-0.1, np.pi + 0.1)
        ax.set_yticks([0, np.pi / 2, np.pi], ["0", "π/2", "π"])
        top = ", ".join(f"{{{k}}}:{v}" for k, v in cnt.most_common(3))
        ax.set_title(f"α_v={a}, ε_v={e}  rep {{{maj}}} (trial {rep['trial']})\n{top}",
                     fontsize=7.5)
        ax.set_xlabel("oscillator index", fontsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes[0, 0].set_ylabel("|Δφ₁,ᵢ|")
    fig.suptitle(f"Fig. 7 profile points, last-100-step average, labels from r2 = {R2_MODE}",
                 fontsize=10)
    plt.tight_layout()
    out = os.path.join(OUTDIR, f"fig7_profile_points_{R2_MODE}.png")
    plt.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
