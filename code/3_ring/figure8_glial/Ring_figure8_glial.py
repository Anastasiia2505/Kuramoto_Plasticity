"""
Karimian et al. 2019 (arXiv 1902.06272) Figure 8 with the glial velocity rule.

Figure 8 is the pairwise coupling K_ij (averaged over the last 100 steps) that
emerges in the SAME simulations as Figure 7 (Scenario III: K and v both plastic):
a state map over (alpha_v, eps_v) plus one K matrix per state, and Fig. S3c shows
the matrix at every grid point. Here Eq. 5 is replaced by the glial rule

    A_i(t)   = |(1/N) sum_j K_ij exp(i theta_j(t - tau_ij))|
    dv_ij/dt = eps_v * (alpha_v * A_i - v_ij),    v_ij >= 0.1

and nothing else changes. Kernel, seeds, grid, classifier and vote are those of
../figure7_myelin/Ring_figure7_myelin.py (RULE=glial); the only addition is that
K and v are averaged over the last 100 steps and kept.

Usage:
  DRIVE=sender python Ring_figure8_glial.py D     v_ij driven by A_j instead of A_i
  OMEGA_STD=0.1 python Ring_figure8_glial.py D    frequency spread of our Fig 7 reruns
  python Ring_figure8_glial.py results            run (resumable) + plot
  python Ring_figure8_glial.py results --plot     re-plot from the saved files
  python Ring_figure8_glial.py results --check F  compare with a Fig 7 trials.jsonl
"""
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
from numba import njit

N = 100
L = 1.0
OMEGA_MEAN = 1.0
# 0.01 is the number printed in the paper, N(1, 0.01), read as a standard deviation;
# our Figure 7 reruns used 0.1 (the same number read as a variance)
OMEGA_STD = float(os.environ.get("OMEGA_STD", "0.01"))
# Which end of the connection j -> i sets its speed. "receiver" (A_i) is the rule of
# the Figure 7 glial runs; "sender" (A_j) is the variant where the axon's own cell does.
DRIVE = os.environ.get("DRIVE", "receiver")
assert DRIVE in ("receiver", "sender"), DRIVE
DT = 0.01
T_STEPS = 19000
WINDOW = 100
EPS_S, ALPHA_S = 0.1, 1.0
V_INIT, V_MIN, V_MAX = 0.14, 0.1, 1e4            # paper floor, no ceiling
# The paper's main-text maps label alpha_v 0..10, but its supplement (S3b-e) labels
# the same 11 columns 0..1 and Fig. 9's v_ij stays below 1, so 0..1 is the range to
# match. 0.14 is the paper's "erratic" value; 2, 5, 10 cover the main-text labels.
ALPHAS = [0, 0.1, 0.14, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 2, 5, 10]
EPSS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]
M_CANDIDATES = (0, 0.5, 1, 1.5, 2)
ERRATIC_THRESHOLD = 0.3
N_TRIALS = int(os.environ.get("N_TRIALS", "50"))
BASE_SEED = 5000

args = [a for i, a in enumerate(sys.argv[1:]) if not a.startswith("--") and sys.argv[i] != "--check"]
OUTDIR = args[0] if args else "results"
TRIALS_FILE = os.path.join(OUTDIR, "trials.jsonl")
# K matrix of every trial (float16, 20 kB each); scratch, can live outside OUTDIR
KDIR = os.environ.get("KDIR", os.path.join(OUTDIR, "K_all"))


@njit(cache=True, fastmath=True)
def _run(theta0, omega, d, alpha_v, eps_v, t_steps, window, dt, eps_s, alpha_s,
         v_init, v_min, v_max, buf_len, sender):
    n = theta0.shape[0]
    K = np.full((n, n), alpha_s)
    v = np.full((n, n), v_init)
    for i in range(n):
        K[i, i] = 0.0
    # the buffer stores cos and sin of past phases, so the inner loop needs no trig
    bufc = np.empty((buf_len, n))
    bufs = np.empty((buf_len, n))
    for k in range(buf_len):                       # free-running history
        for i in range(n):
            ph = theta0[i] + omega[i] * (k - buf_len + 1) * dt
            bufc[k, i] = np.cos(ph)
            bufs[k, i] = np.sin(ph)
    theta = theta0.copy()
    out = np.empty((window, n))
    K_avg = np.zeros((n, n))                       # averages over the last `window` steps
    v_avg = np.zeros((n, n))
    dtheta = np.empty(n)
    A = np.zeros(n)
    plastic = eps_v != 0.0
    for t in range(t_steps):
        slot = t % buf_len
        for i in range(n):                        # write first: zero delay reads theta(t)
            bufc[slot, i] = np.cos(theta[i])
            bufs[slot, i] = np.sin(theta[i])
        for i in range(n):
            ci = bufc[slot, i]
            si = bufs[slot, i]
            acc = 0.0
            zr = 0.0
            zi = 0.0
            for j in range(n):
                if i == j:
                    continue
                k0 = int(np.floor(d[i, j] / v[i, j] / dt + 0.5))
                if k0 > buf_len - 1:
                    k0 = buf_len - 1
                row = (slot - k0) % buf_len
                cj = bufc[row, j]
                sj = bufs[row, j]
                sin_diff = si * cj - ci * sj               # sin(theta_i(t) - theta_j(t - tau_ij))
                cos_diff = ci * cj + si * sj
                acc -= K[i, j] * sin_diff                           # Eq. 1
                zr += K[i, j] * cj
                zi += K[i, j] * sj
                K[i, j] += dt * eps_s * (alpha_s * cos_diff - K[i, j])   # Eq. 4
            dtheta[i] = omega[i] + acc / n
            a_i = np.sqrt(zr * zr + zi * zi) / n
            A[i] = a_i
        if plastic:
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    a = A[j] if sender else A[i]
                    vij = v[i, j] + dt * eps_v * (alpha_v * a - v[i, j])   # glial rule, replaces Eq. 5
                    if vij < v_min:
                        vij = v_min
                    elif vij > v_max:
                        vij = v_max
                    v[i, j] = vij
        for i in range(n):
            theta[i] += dt * dtheta[i]
        if t >= t_steps - window:
            for i in range(n):
                out[t - (t_steps - window), i] = theta[i]
                for j in range(n):
                    K_avg[i, j] += K[i, j] / window
                    v_avg[i, j] += v[i, j] / window
    return out, K_avg, v_avg, A


def ring_dist(n):
    idx = np.arange(n)
    raw = np.abs(idx[:, None] - idx[None, :]).astype(float)
    return (L / n) * np.minimum(raw, n - raw), np.minimum(raw, n - raw).astype(int)


def scores(win):
    j = np.arange(win.shape[1])
    out = {}
    for m in M_CANDIDATES:
        for sign in ((1,) if m == 0 else (1, -1)):
            ph = sign * 2 * np.pi * m * j / win.shape[1]
            z1 = np.mean(np.exp(1j * (win + ph)), axis=1)
            zp = np.mean(np.exp(2j * (win + ph)), axis=1)
            out[f"{m}|{sign}"] = dict(r1=float(np.abs(z1).mean()),
                                      r2c=float(np.abs(zp - z1 ** 2).mean()),
                                      r2p=float(np.abs(np.abs(zp) - np.abs(z1)).mean()))
    return out


def classify(sc, r2_mode):
    key2 = "r2c" if r2_mode == "complex" else "r2p"
    best, lab = -1.0, None
    for k, s in sc.items():
        m = k.split("|")[0]
        if s["r1"] > best:
            best, lab = s["r1"], f"{m},s"
        if s[key2] > best:
            best, lab = s[key2], f"{m},d"
    return ("erratic" if best < ERRATIC_THRESHOLD else lab), best


def vote(labels):
    n = len(labels)
    base = dict(n_trials=n, erratic_frac=labels.count("erratic") / n,
                counts=dict(Counter(labels)))
    if base["erratic_frac"] > 0.5:
        return dict(result="erratic", characteristic=None, secondary=None, **base)
    ch, c = Counter(k for k in labels if k != "erratic").most_common(1)[0]
    if c / n >= 0.70:
        return dict(result="characterized", characteristic=ch, secondary=None, **base)
    rest = [k for k in labels if k != ch]
    sec, s = Counter(rest).most_common(1)[0]
    if s / len(rest) >= 0.50:
        return dict(result="with_secondary", characteristic=ch, secondary=sec, **base)
    return dict(result="uncharacterizable", characteristic=ch, secondary=None, **base)




def cluster_split(win, sc):
    """Best wave mode (all candidate m, either cluster count), then the two
    clusters: remove the wave and cut the ring of phases at +-90 deg from the
    two-cluster axis. Returns mode, sign, side (+1 majority / -1 minority)."""
    best = max(sc, key=lambda k: max(sc[k]["r1"], sc[k]["r2p"]))
    m, sign = float(best.split("|")[0]), int(best.split("|")[1])
    flat = np.exp(1j * (win + sign * 2 * np.pi * m * np.arange(N) / N))
    flat = flat * np.exp(-0.5j * np.angle(np.mean(flat ** 2, axis=1, keepdims=True)))
    # the axis is defined up to pi; align every step with the last one
    s = np.sign(np.real(np.sum(flat * np.conj(flat[-1]), axis=1, keepdims=True)))
    side = np.where(np.real((flat * s).mean(0)) >= 0, 1, -1)
    if (side == 1).sum() < N / 2:
        side = -side
    return m, sign, side


def simulate(alpha_v, eps_v, seed):
    rng = np.random.default_rng(seed)
    omega = rng.normal(OMEGA_MEAN, OMEGA_STD, N)
    theta0 = rng.uniform(0, 2 * np.pi, N)
    d, _ = ring_dist(N)
    buf_len = int(np.ceil(d.max() / V_MIN / DT)) + 3
    return _run(theta0, omega, d, float(alpha_v), float(eps_v), T_STEPS, WINDOW, DT,
                EPS_S, ALPHA_S, V_INIT, V_MIN, V_MAX, buf_len, DRIVE == "sender")


def kfile(xi, yi, trial):
    return os.path.join(KDIR, f"K_{xi}_{yi}_{trial}.npy")


def work(job):
    xi, yi, trial = job
    win, K, v, A = simulate(ALPHAS[xi], EPSS[yi], BASE_SEED + trial)
    np.save(kfile(xi, yi, trial), K.astype(np.float16))
    sc = scores(win)
    dphi = np.angle(np.mean(np.exp(1j * (win - win[:, :1])), axis=0))
    m, sign, side = cluster_split(win, sc)
    off = ~np.eye(N, dtype=bool)
    same = np.equal.outer(side, side) & off
    cross = np.not_equal.outer(side, side)
    return dict(xi=xi, yi=yi, trial=trial, alpha_v=ALPHAS[xi], eps_v=EPSS[yi],
                label_paper=classify(sc, "paper")[0], label_complex=classify(sc, "complex")[0],
                abs_dphi=[round(float(q), 3) for q in np.abs(dphi)],
                mode=m, sign=sign, side=side.tolist(),
                minority=int((side == -1).sum()),
                K_mean=float(K[off].mean()), K_abs=float(np.abs(K[off]).mean()),
                K_neg_frac=float((K[off] < 0).mean()),
                K_same=float(K[same].mean()),
                K_cross=float(K[cross].mean()) if cross.any() else None,
                K_asym=float(np.abs(K - K.T)[off].mean()),
                v_mean=float(v[off].mean()),
                v_row_spread=float(v.sum(1).std() / (N - 1)),
                A_mean=float(A.mean()))


def load():
    if not os.path.exists(TRIALS_FILE):
        return []
    with open(TRIALS_FILE) as f:
        return [json.loads(l) for l in f if l.strip()]


def run_sweep():
    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(KDIR, exist_ok=True)
    done = {(d["xi"], d["yi"], d["trial"]) for d in load()}
    todo = [(xi, yi, t) for t in range(N_TRIALS) for yi in range(len(EPSS))
            for xi in range(len(ALPHAS))
            if not (EPSS[yi] == 0 and xi > 0) and (xi, yi, t) not in done]
    print(f"{len(done)} done, {len(todo)} to run", flush=True)
    t0 = time.time()
    with Pool() as pool, open(TRIALS_FILE, "a") as f:
        for k, r in enumerate(pool.imap_unordered(work, todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if k % 100 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"[{k}/{len(todo)}] {el/60:.1f} min, ETA {el/k*(len(todo)-k)/60:.0f} min", flush=True)


def check(path):
    """Same seeds and kernel as Fig 7, so labels and phase profiles must agree."""
    old = {(d["x"], d["y"], d["trial"]): d for d in map(json.loads, open(path))}
    n = same = 0
    worst = 0.0
    for d in load():
        o = old.get((d["alpha_v"], d["eps_v"], d["trial"]))
        if o is None:
            continue
        n += 1
        same += d["label_paper"] == o["label_paper"]
        worst = max(worst, float(np.abs(np.subtract(d["abs_dphi"], o["abs_dphi"])).max()))
    print(f"check vs {path}: {n} trials, {same} identical labels, max |dphi| difference {worst:.3f} rad")


STATE_COLOR = {"0,s": "#3b4fa0", "0,d": "#e02020", "0.5,d": "#ff7fbf", "1,d": "#f2e22a",
               "1.5,d": "#8ec63f", "0.5,s": "#85c1e9", "1,s": "#ff9f1c", "1.5,s": "#17a589",
               "2,s": "#7d3c98", "2,d": "#a569bd", "erratic": "#999999"}
DOT_COLOR = dict(STATE_COLOR, **{"1,d": "#a39200"})   # yellow is unreadable as dots on white
STATE_ORDER = ["1,d", "1.5,d", "0.5,d", "0,d", "0,s"]


def grouped(trials):
    """(xi, yi) -> trials; the frozen eps_v = 0 row is run once and copied across alpha_v."""
    by = {}
    for d in trials:
        for xi in (range(len(ALPHAS)) if d["yi"] == 0 else (d["xi"],)):
            by.setdefault((xi, d["yi"]), []).append(d)
    for v in by.values():
        v.sort(key=lambda d: d["trial"])
    return by


def representative(ts, label):
    return next(d for d in ts if d["label_paper"] == label)


def top_label(r):
    return r["characteristic"] or "erratic"


def load_K(d, reps):
    return reps[f"{d['xi']}_{d['yi']}_{d['trial']}"]


def show_K(ax, K):
    K = K.astype(float).copy()
    return ax.imshow(K, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1,
                     interpolation="nearest", extent=(0.5, N + 0.5, 0.5, N + 0.5))


def pick_states(by, votes):
    """For each state, the grid point where it is most frequent, and its first trial there.
    Ties go to the middle of the tied points. {1,d} comes from the frozen row."""
    out = []
    for s in STATE_ORDER:
        c = {k: votes[k]["counts"].get(s, 0) for k in by if (k[1] == 0) == (s == "1,d")}
        best = max(c.values())
        if best == 0:
            continue
        tied = sorted(k for k in c if c[k] == best)
        k = tied[len(tied) // 2] if s != "1,d" else (0, 0)
        out.append((s, k, best, representative(by[k], s)))
    return out


def draw_map(ax, votes, picks, plt):
    for (xi, yi), r in votes.items():
        ax.add_patch(plt.Rectangle((xi - .5, yi - .5), 1, 1, fc=STATE_COLOR[top_label(r)],
                                   ec="white", lw=0.8))
        disk = {"with_secondary": STATE_COLOR.get(r["secondary"]),
                "uncharacterizable": "white"}.get(r["result"])
        if disk:
            ax.plot(xi, yi, "o", ms=8, mfc=disk, mec="white", mew=1.2)
    for n, (s, (xi, yi), _, _) in enumerate(picks):
        ax.text(xi, yi, "bcdefg"[n], ha="center", va="center", fontsize=10, weight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.2", lw=0.8))
    ax.axvline(ALPHAS.index(1) + .5, color="0.15", lw=1.2, ls="--")
    ax.set_xlim(-.5, len(ALPHAS) - .5)
    ax.set_ylim(-.5, len(EPSS) - .5)
    ax.set_xticks(range(len(ALPHAS)), [f"{a:g}" for a in ALPHAS])
    ax.set_yticks(range(len(EPSS)), [f"{e:.2f}" for e in EPSS])
    ax.set_xlabel(r"$\alpha_v$  (dashed line: end of the paper's 0 to 1 range, then 2, 5, 10)")
    ax.set_ylabel(r"$\varepsilon_v$")
    used = {top_label(r) for r in votes.values()} | {r["secondary"] for r in votes.values() if r["secondary"]}
    h = [plt.Line2D([], [], marker="s", ls="", ms=10, color=STATE_COLOR[k],
                    label=k if k == "erratic" else f"{{{k}}}") for k in STATE_COLOR if k in used]
    h.append(plt.Line2D([], [], marker="o", ls="", ms=8, mfc="0.6", mec="0.3", label="disk: secondary state"))
    if any(r["result"] == "uncharacterizable" for r in votes.values()):
        h.append(plt.Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec="0.3", label="white disk: no clear secondary"))
    ax.legend(handles=h, bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9, frameon=False)


def plot_main(by, votes, reps, plt):
    picks = pick_states(by, votes)
    nc = len(picks)
    fig = plt.figure(figsize=(3.1 * nc, 15.2))
    gs = fig.add_gridspec(4, nc, height_ratios=[1.35, 1, 0.8, 1], hspace=0.42, wspace=0.28,
                          left=0.115, right=0.93, top=0.935, bottom=0.045)
    axm = fig.add_subplot(gs[0, :])
    draw_map(axm, votes, picks, plt)
    box = axm.get_position()
    axm.set_position([box.x0, box.y0, box.width * 0.82, box.height])
    axm.set_title(f"(a) Most frequent state over {max(len(v) for v in by.values())} trials", fontsize=11, loc="left")
    im = None
    for c, (s, (xi, yi), n, d) in enumerate(picks):
        K = load_K(d, reps)
        side = np.array(d["side"])
        ax = fig.add_subplot(gs[1, c])
        im = show_K(ax, K)
        alpha = "any" if yi == 0 else f"{ALPHAS[xi]:g}"
        ax.set_title(f"({'bcdefg'[c]}) {{{s}}}, {n}/{len(by[(xi, yi)])} trials\n"
                     rf"$\alpha_v$={alpha}, $\varepsilon_v$={EPSS[yi]:g}", fontsize=10)
        axp = fig.add_subplot(gs[2, c])
        axp.plot(np.arange(1, N + 1), d["abs_dphi"], ".", ms=5, color=DOT_COLOR[s])
        axp.set_ylim(-0.15, np.pi + 0.15)
        axp.set_yticks([0, np.pi / 2, np.pi], ["0", "π/2", "π"])
        axs = fig.add_subplot(gs[3, c])
        order = np.concatenate([np.flatnonzero(side == 1), np.flatnonzero(side == -1)])
        show_K(axs, K[np.ix_(order, order)])
        cut = (side == 1).sum() + 0.5
        axs.axhline(cut, color="k", lw=0.8); axs.axvline(cut, color="k", lw=0.8)
        axs.set_title(f"clusters of {(side == 1).sum()} and {(side == -1).sum()}", fontsize=9)
        for a in (ax, axp, axs):
            a.set_xticks([1, 50, 100])
        for a in (ax, axs):
            a.set_yticks([1, 50, 100])
        ax.set_xlabel("j"); axp.set_xlabel("oscillator i"); axs.set_xlabel("j, sorted")
        if c == 0:
            ax.set_ylabel("$K_{ij}$ in ring order\n\ni")
            axp.set_ylabel(r"$|\Delta\varphi_{1,i}|$")
            axs.set_ylabel("same $K_{ij}$, sorted by\ncluster, then ring position\n\ni, sorted")
    cax = fig.add_axes([0.945, 0.40, 0.012, 0.16])
    fig.colorbar(im, cax=cax, ticks=[-1, 0, 1], label="$K_{ij}$")
    fig.suptitle("Karimian et al. 2019 Figure 8 with the glial velocity rule\n"
                 rf"$\dot v_{{ij}}=\varepsilon_v(\alpha_v A_{'j' if DRIVE == 'sender' else 'i'} - v_{{ij}})$, $v_{{ij}}\geq 0.1$;  "
                 rf"$\omega_i\sim N(1,\,\mathrm{{sd}}={OMEGA_STD:g})$;  K averaged over the last 100 steps", fontsize=12)
    out = os.path.join(OUTDIR, "fig8_glial_main.png")
    fig.savefig(out, dpi=140); plt.close(fig); print("saved", out)
    return picks


def plot_grid(by, votes, reps, plt, kind):
    """Fig. S3c / S3b analogue: every grid cell, laid out like the map."""
    nx, ny = len(ALPHAS), len(EPSS)
    fig, axes = plt.subplots(ny, nx, figsize=(1.25 * nx + 0.8, 1.32 * ny + 1.4))
    im = None
    for yi in range(ny):
        for xi in range(nx):
            ax = axes[ny - 1 - yi, xi]
            ax.set_xticks([]); ax.set_yticks([])
            if xi == 0:
                ax.set_ylabel(f"{EPSS[yi]:.2f}", fontsize=10)
            if yi == 0:
                ax.set_xlabel(f"{ALPHAS[xi]:g}", fontsize=10)
            ts = by.get((xi, yi))
            if not ts:
                continue
            s = top_label(votes[(xi, yi)])
            d = representative(ts, s)
            if kind == "K":
                im = show_K(ax, load_K(d, reps))
            elif kind == "K_sorted":
                side = np.array(d["side"])
                order = np.concatenate([np.flatnonzero(side == 1), np.flatnonzero(side == -1)])
                im = show_K(ax, load_K(d, reps)[np.ix_(order, order)])
            else:
                ax.plot(np.arange(1, N + 1), d["abs_dphi"], ".", ms=2.2, color=DOT_COLOR[s])
                ax.set_xlim(0, N + 1); ax.set_ylim(-0.15, np.pi + 0.15)
                if xi == nx - 1:
                    ax.yaxis.tick_right(); ax.set_yticks([0, np.pi], ["0", "π"], fontsize=7)
            for sp in ax.spines.values():
                sp.set_edgecolor(STATE_COLOR[s]); sp.set_linewidth(2.5)
            name = s if s == "erratic" else f"{{{s}}}"
            ax.set_title(f"{name} {votes[(xi, yi)]['counts'][s]}", fontsize=7, pad=3)
    fig.supxlabel(r"$\alpha_v$", fontsize=12); fig.supylabel(r"$\varepsilon_v$", fontsize=12)
    what = {"K": r"Coupling matrices $K_{ij}$ (i up, j across, both 1 to 100)",
            "K_sorted": r"Coupling matrices $K_{ij}$ with oscillators sorted by cluster, then ring position,",
            "profile": r"Phase profiles $|\Delta\varphi_{1,i}|$ (0 to π) against oscillator i"}[kind]
    fig.suptitle(f"{what} over the whole grid, glial velocity rule, {DRIVE} activity, frequency sd {OMEGA_STD:g}\n"
                 "one trial per cell carrying that cell's most frequent state; border = state, "
                 ""
                 f"number = trials out of {max(len(v) for v in by.values())} in that state", fontsize=11)
    fig.tight_layout(rect=(0.01, 0.01, 1 if kind == "profile" else 0.95, 0.985))
    if kind != "profile":
        fig.colorbar(im, cax=fig.add_axes([0.96, 0.4, 0.01, 0.2]), ticks=[-1, 0, 1], label="$K_{ij}$")
    out = os.path.join(OUTDIR, f"fig8_glial_{kind}_grid.png")
    fig.savefig(out, dpi=130); plt.close(fig); print("saved", out)


def collect_reps(by):
    """Keep one K matrix per (grid point, state) in a single file, so the figures
    can be redrawn without the full set of matrices."""
    path = os.path.join(OUTDIR, "K_representatives.npz")
    if not os.path.isdir(KDIR):
        return dict(np.load(path))
    reps = {}
    for ts in by.values():
        for s in {d["label_paper"] for d in ts}:
            d = representative(ts, s)
            reps[f"{d['xi']}_{d['yi']}_{d['trial']}"] = np.load(kfile(d["xi"], d["yi"], d["trial"]))
    np.savez_compressed(path, **reps)
    return reps


def summary(trials):
    """Structure of K per state, over all trials with that label (frozen row counted once)."""
    rows = {}
    for s in STATE_COLOR:
        ts = [d for d in trials if d["label_paper"] == s]
        if ts:
            med = lambda k: float(np.median([d[k] for d in ts if d[k] is not None])) \
                if any(d[k] is not None for d in ts) else None
            rows[s] = dict(trials=len(ts), **{k: med(k) for k in
                      ("minority", "K_mean", "K_abs", "K_neg_frac", "K_same", "K_cross",
                       "K_asym", "v_mean")},
                      single_cluster=sum(d["minority"] == 0 for d in ts))
    return rows


def plot_all():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    trials = load()
    by = grouped(trials)
    votes = {k: vote([d["label_paper"] for d in v]) for k, v in by.items()}
    with open(os.path.join(OUTDIR, "voting_paper.json"), "w") as f:
        json.dump([dict(alpha_v=ALPHAS[x], eps_v=EPSS[y], **r) for (x, y), r in sorted(votes.items())], f, indent=1)
    with open(os.path.join(OUTDIR, "K_summary_by_state.json"), "w") as f:
        json.dump(summary(trials), f, indent=1)
    reps = collect_reps(by)
    plot_main(by, votes, reps, plt)
    plot_grid(by, votes, reps, plt, "K")
    plot_grid(by, votes, reps, plt, "K_sorted")
    plot_grid(by, votes, reps, plt, "profile")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check(sys.argv[sys.argv.index("--check") + 1])
    else:
        if "--plot" not in sys.argv:
            run_sweep()
        plot_all()
