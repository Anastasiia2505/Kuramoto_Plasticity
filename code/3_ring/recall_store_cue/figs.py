"""Figures from the saved runs. python figs.py"""
from analyse import *
import json
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.titlesize": 9.5, "figure.dpi": 150, "lines.linewidth": 1.8})
os.makedirs(FIG, exist_ok=True)
S = json.load(open(os.path.join(OUT, "summary.json")))
z = np.load(os.path.join(RES, "single.npz")); q = np.load(os.path.join(RES, "intrinsic.npz"))
RULES3 = ("fixed", "pairwise", "glial", "updown")
sm = lambda x: np.convolve(np.pad(x, 10, mode="edge"), np.ones(21) / 21, "valid")

# 1 phase profiles; network = the one closest to the median alignment of all rules at D = 0.10
al = np.array([w(z[f"curve|{c}|learned|cue|1"][:, 0, 1], CUE_LATE) for c in RULES3])
net = int(np.argmin(np.abs(al - np.median(al, 1, keepdims=True)).sum(0)))
fig, ax = plt.subplots(4, 4, figsize=(11, 8.6), sharex=True, sharey=True)
for r, c in enumerate(RULES3):
    p = q[f"perm|{c}"][net]
    for k, t in enumerate(("End of store", "End of rest (no drive)", "End of cue (10 of 30 driven)", "40 units after the cue")):
        a, y = ax[r, k], q[f"prof|{c}"][net][k]
        for s, col, m, sz, l in ((p[M:], "#c4c4c4", "o", 9, "not stored"), (p[Q:M], "#257de0", "o", 24, "stored, not cued"),
                                 (p[:Q], "#f47230", "^", 28, "stored, cued")):
            a.scatter(s, y[s], s=sz, c=col, marker=m, lw=0, label=l)
        a.set_ylim(-4.4, np.pi); a.set_yticks([-np.pi, 0, np.pi], ["-π", "0", "π"]); a.axhline(0, c="#dddddd", lw=.8, zorder=0)
        R = np.abs(np.exp(1j * y[p[Q:M]]).mean())
        a.text(.98, .03, f"R (blue) = {R:.2f}", transform=a.transAxes, ha="right", fontsize=8)
        if r == 0: a.set_title(t)
        if r == 3: a.set_xlabel("position on the ring")
    ax[r, 0].set_ylabel(NAME[c].replace(" (", "\n(") + "\nphase relative to cue", fontsize=8.5)
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False)
fig.suptitle(f"Phase profiles of one network (number {net}), recall noise D = 0.10", y=.955, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(os.path.join(FIG, "phase_profiles.png")); plt.close(fig)

# 2 traces with and without cue
fig, ax = plt.subplots(2, 4, figsize=(11.5, 5.2), sharex=True, sharey="row")
for k, c in enumerate(RULES3):
    for r, (m, yl) in enumerate(((0, "R of the uncued members"), (1, "alignment with the cue"))):
        a = ax[r, k]; a.axvspan(60, 140, color="#f3efe6", lw=0)
        for kind, s, col, lab in (("cue", 0, COL[c] if c != "fixed" else "#333333", "uncued members, with cue"),
                                  ("none", 0, "#999999", "uncued members, no cue"), ("cue", 1, "#f2a600", "not stored, with cue")):
            x = z[f"curve|{c}|learned|{kind}|1"][:, s, m]; mu = x.mean(0); se = x.std(0) / np.sqrt(len(x))
            a.fill_between(T, sm(mu - 1.96 * se), sm(mu + 1.96 * se), color=col, alpha=.18, lw=0)
            a.plot(T, sm(mu), c=col, ls="--" if kind == "none" else "-", label=lab)
        if r == 0: a.set_title(NAME[c]); a.text(100, .02, "cue on", ha="center", fontsize=8, color="#666666")
        else: a.set_xlabel("time after store")
        if k == 0: a.set_ylabel(yl)
ax[0, 0].set_ylim(0, .8)
h = [plt.Line2D([], [], c="#333333"), plt.Line2D([], [], c="#999999", ls="--"), plt.Line2D([], [], c="#f2a600")]
fig.legend(h, ["uncued members, with cue (coloured by rule)", "uncued members, no cue", "not stored, with cue"], loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig(os.path.join(FIG, "recall_traces.png")); plt.close(fig)

# 3 noise sweep
fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.6))
for c in CONDS:
    g = lambda key: np.array([S[f"single|{c}|learned|{i}"][key] for i in range(5)])
    st = dict(c=COL[c], marker="o", ms=4, ls=":" if c == "fixed_fast" else "-", label=NAME[c])
    for a, key in ((ax[0], "R_none"), (ax[1], "align"), (ax[3], "non_align")):
        y = g(key); a.errorbar(D_RECALL, y[:, 0], [y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], elinewidth=1, **st)
    y, e = g("lag_rad"), g("lag_ci")
    ax[2].errorbar(D_RECALL[:3], y[:3], [(y - e[:, 0])[:3], (e[:, 1] - y)[:3]], elinewidth=1, **st)
u = [S[f"single|fixed|untrained|{i}"] for i in range(5)]
for a, key in ((ax[0], "R_none"), (ax[1], "align")):
    a.plot(D_RECALL, [x[key][0] for x in u], c="#cccccc", lw=1.2); a.text(.22, u[-1][key][0] - .015, "untrained", ha="right", va="top", color="#888888", fontsize=8)
for a, t in zip(ax, ("Synchrony R without any cue", "Alignment with the cue", "Lag behind the cue (rad)", "Unstored oscillators:\nalignment with the cue")):
    a.set_title(t); a.set_xlabel("noise D during recall")
ax[2].axhline(0, c="#cccccc", lw=.8, zorder=0); ax[3].axhline(0, c="#cccccc", lw=.8, zorder=0); ax[2].set_xticks(D_RECALL[:3])
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(os.path.join(FIG, "noise_sweep.png")); plt.close(fig)

# 4 which part holds the memory; cue size; learning on; two assemblies
fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.6)); xs = np.arange(4)
def bars(a, keys, labs, cols, field="align"):
    for j, (kf, lab, col) in enumerate(zip(keys, labs, cols)):
        y = np.array([S[kf(c)][field] for c in RULES3]); x = xs + (j - (len(keys) - 1) / 2) * .38
        a.bar(x, y[:, 0], .34, color=col, label=lab); a.errorbar(x, y[:, 0], [y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt="none", ecolor="#444444", elinewidth=1)
    a.set_xticks(xs, ["fixed", "pairwise", "glial", "up/down"]); a.axhline(0, c="#999999", lw=.8); a.legend(frameon=False, fontsize=7.5, loc="upper right")
bars(ax[0], [lambda c: f"single|{c}|learned|1", lambda c: f"single|{c}|{'learned' if c == 'fixed' else 'v_reset'}|1"], ["learned K and v", "learned K, v reset to 0.14"], ["#257de0", "#b0b0b0"])
ax[0].set_title("Alignment after resetting speeds\n(D = 0.10)")
for c in CONDS:
    y = np.array([S[f"cuesize|{c}|learned|{i}"]["align"] for i in range(4)])
    ax[1].errorbar((3, 6, 10, 15), y[:, 0], [y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], c=COL[c], marker="o", ms=4, ls=":" if c == "fixed_fast" else "-", elinewidth=1, label=NAME[c].split(" (")[0] + (" 0.5" if c == "fixed_fast" else ""))
ax[1].set_xlabel("members cued (of 30)"); ax[1].set_title("Alignment against cue size\n(D = 0.14)"); ax[1].legend(frameon=False, fontsize=7)
bars(ax[2], [lambda c: f"single|{c}|learned|1", lambda c: f"plastic|{c}|learned|0"], ["K and v frozen", "K and v keep learning"], ["#257de0", "#b0b0b0"])
ax[2].set_title("Alignment if learning stays on\n(D = 0.10)")
for j, (f, lab, col) in enumerate((("gain", "cued assembly A", "#257de0"), ("other_gain", "other assembly B", "#b0b0b0"))):
    y = np.array([S[f"pair|{c}|learned|0"][f] for c in RULES3]); x = xs + (j - .5) * .38
    ax[3].bar(x, y[:, 0], .34, color=col, label=lab); ax[3].errorbar(x, y[:, 0], [y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt="none", ecolor="#444444", elinewidth=1)
ax[3].set_xticks(xs, ["fixed", "pairwise", "glial", "up/down"]); ax[3].axhline(0, c="#999999", lw=.8); ax[3].legend(frameon=False, fontsize=7.5)
ax[3].set_title("Two stored assemblies: change in R\ncaused by cueing A (D = 0.10)")
for a in (ax[0], ax[2]): a.set_ylim(-.2, .85)
ax[3].set_ylim(-.05, .26); ax[1].set_xticks((3, 6, 10, 15))
fig.tight_layout(); fig.savefig(os.path.join(FIG, "controls.png")); plt.close(fig)
print("profile network", net)
