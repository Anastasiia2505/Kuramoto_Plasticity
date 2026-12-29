"""Statistics and figures of the two-memory runs. python analyse_overlap.py -> summary_overlap.json, figures/overlap_*.png

Locking of a set to the cue = |mean over networks of the complex order parameter relative to the cue|. Unlike the alignment (its real part)
it does not fall when a set follows the cue with a constant lag, so rules with different lags can be compared. Leak = locking of B only."""
from analyse import *
from run_overlap import SHARED, groups

SETS = ("A", "shared", "B", "neither")
z = np.load(os.path.join(RES, "overlap.npz"))
DS = sorted({k.split("|")[-1] for k in z if k.startswith("z|")})
rng = np.random.default_rng(0)
n = len(z["perm|fixed|0"])
IX = rng.integers(0, n, (4000, n))
ci = lambda est, b: [round(float(x), 3) for x in (est, *np.nanpercentile(b, [2.5, 97.5]))]
out, L = {}, {}
for D in DS:
    for c in CONDS:
        for s in SHARED:
            cu, no = z[f"z|{c}|{s}|cue|{D}"], z[f"z|{c}|{s}|none|{D}"]
            Lb, Le = np.abs(cu[IX].mean(1)), np.abs(cu.mean(0))
            L[c, s, D] = Le, Lb
            r = {"locking_" + k: ci(Le[i], Lb[:, i]) for i, k in enumerate(SETS) if not (s == 0 and i == 1)}
            r["locking_B_no_cue"] = ci(np.abs(no[:, 2].mean()), np.abs(no[:, 2][IX].mean(1)))
            r["align_A"], r["align_B"] = boot(cu[:, 0].real), boot(cu[:, 2].real)
            r["selectivity_A_minus_B"] = ci(Le[0] - Le[2], Lb[:, 0] - Lb[:, 2])
            r["lag_A"], r["lag_B"] = (round(float(np.angle(cu[:, i].mean())), 2) for i in (0, 2))
            g = np.stack([z[f"curve|{c}|{s}|cue|{D}"][:, i, 0][:, CUE_LATE].mean(1) - z[f"curve|{c}|{s}|none|{D}"][:, i, 0][:, CUE_LATE].mean(1) for i in (0, 2)])
            r["R_gain_A"], r["R_gain_B"] = boot(g[0]), boot(g[1])
            r["R_none_A"] = boot(z[f"curve|{c}|{s}|none|{D}"][:, 0, 0][:, CUE_LATE].mean(1))
            out[f"{c}|{s}|{D}"] = r
    for s in SHARED:                                  # paired between rules: same networks
        for c in ("pairwise", "glial", "updown", "fixed_fast"):
            d = lambda i: ci(L[c, s, D][0][i] - L["fixed", s, D][0][i], L[c, s, D][1][:, i] - L["fixed", s, D][1][:, i])
            sel = [x[..., 0] - x[..., 2] for x in L[c, s, D]]; sf = [x[..., 0] - x[..., 2] for x in L["fixed", s, D]]
            out[f"diff_from_fixed|{c}|{s}|{D}"] = dict(locking_A=d(0), locking_B=d(2), selectivity=ci(sel[0] - sf[0], sel[1] - sf[1]))
    for c in CONDS:                                   # does overlap raise the leak
        for s in SHARED[1:]:
            out[f"overlap_effect|{c}|{s}|{D}"] = {k: ci(L[c, s, D][0][i] - L[c, 0, D][0][i], L[c, s, D][1][:, i] - L[c, 0, D][1][:, i]) for i, k in ((0, "A"), (2, "B"))}
for c in CONDS:                                       # stored pull of a whole group on one cell, and speeds
    for s in SHARED:
        kv = z[f"kv|{c}|{s}"].mean(0)
        out[f"stored|{c}|{s}"] = dict(pull_rowsASB_colsASB=np.round(kv[:3, :3, 0], 3).tolist(), v=[[None if np.isnan(x) else round(float(x), 3) for x in r] for r in kv[:3, :3, 1]])
json.dump(out, open(os.path.join(OUT, "summary_overlap.json"), "w"), indent=1)

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.titlesize": 9.5, "figure.dpi": 150})
D0, RULES3 = DS[0], ("fixed", "pairwise", "glial", "updown")
# locking of A, shared, B, neither against overlap
fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.7), sharey=True)
for a, i, t in zip(ax, range(4), ("A only, not cued (recall)", "Shared cells", "B only (leak into the other memory)", "In neither memory")):
    for j, c in enumerate(CONDS):
        ss = [s for s in SHARED if not (i == 1 and s == 0)]
        y = np.array([out[f"{c}|{s}|{D0}"]["locking_" + SETS[i]] for s in ss])
        a.errorbar(np.array(ss) + (j - 2) * .25, y[:, 0], [y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], c=COL[c], marker="o", ms=4, lw=1.7, elinewidth=1, ls=":" if c == "fixed_fast" else "-", label=NAME[c])
    a.set_title(t); a.set_xlabel("cells shared by A and B (of 30)"); a.set_xticks(SHARED); a.set_ylim(0, .8)
ax[0].set_ylabel("locking to the cue given to A")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(os.path.join(FIG, "overlap_leak.png")); plt.close(fig)
# phase profiles at overlap 12, network closest to the medians
s = 12
d = np.array([[z[f"z|{c}|{s}|cue|{D0}"][:, i].real for i in (0, 2)] for c in RULES3])
net = int(np.argmin(np.abs(d - np.median(d, 2, keepdims=True)).sum((0, 1))))
fig, ax = plt.subplots(4, 2, figsize=(9.5, 9), sharex=True, sharey=True)
ST = (("neither", "#cccccc", "o", 9), ("A only, not cued", "#257de0", "o", 28), ("shared", "#00b894", "s", 26), ("B only", "#f47230", "D", 20), ("A only, cued", "#191919", "^", 26))
for r, c in enumerate(RULES3):
    g = groups(z[f"perm|{c}|{s}"][net], s)
    for k, t in enumerate(("End of rest (before the cue)", "End of cue (10 A-only cells driven)")):
        a, y = ax[r, k], z[f"prof|{c}|{s}|{D0}"][net][k]
        for (lab, col, m, sz), ix in zip(ST, (g[4], g[1], g[2], g[3], g[0])):
            a.scatter(ix, y[ix], s=sz, c=col, marker=m, lw=0, label=lab)
        a.set_ylim(-4.4, np.pi); a.set_yticks([-np.pi, 0, np.pi], ["-π", "0", "π"]); a.axhline(0, c="#dddddd", lw=.8, zorder=0)
        al = [np.exp(1j * y[g[i]]).mean().real for i in (1, 2, 3)]
        a.text(.99, .02, "alignment: A %.2f, shared %.2f, B %.2f" % tuple(al), transform=a.transAxes, ha="right", fontsize=8)
        if r == 0: a.set_title(t)
        if r == 3: a.set_xlabel("position on the ring")
    ax[r, 0].set_ylabel(NAME[c].replace(" (", "\n(") + "\nphase relative to cue", fontsize=8.5)
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=5, frameon=False)
fig.suptitle(f"Two memories sharing 12 of 30 cells, network {net}, recall noise D = {D0}", y=.955, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(os.path.join(FIG, "overlap_phase_profiles.png")); plt.close(fig)
if __name__ == "__main__":
    for k, r in out.items(): print(k, str(r).replace("'", ""))
