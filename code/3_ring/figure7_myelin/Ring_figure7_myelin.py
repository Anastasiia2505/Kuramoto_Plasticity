"""
Karimian et al. 2019 Figure 7 protocol, with the pairwise Hebbian velocity rule
(Eq. 5) swapped for one of Jude's two myelin rules. Everything else is the
50-trial Figure 7 rerun (figure7/Ring_figure7_50trials.py): same ring, same
K_ij rule (Eq. 4), same omega ~ N(1, 0.1), same seeds, same classifier and
ensemble vote, same delay-buffer fix (theta(t) is written BEFORE delayed phases
are read, so zero-step delays read the present phase).

Rules (A_i is the glial activity signal of Jude's scripts in
"glia velocity plasticity/": the delayed, K-weighted local field at oscillator i,
A_i(t) = |(1/N) sum_j K_ij exp(i theta_j(t - tau_ij))|, applied to every v_ij in row i):

  RULE=glial   (single-rate myelin plasticity)
      dv_ij/dt = eps_v * (alpha_v * A_i - v_ij),     v >= 0.1 (paper floor)
      Grid axes are the paper's: alpha_v (x), eps_v (y). Only Eq. 5 changes.

  RULE=updown  (separate myelination / demyelination)
      dv_ij/dt = eps_up * A_i * (V_MAX - v_ij) - eps_down * (v_ij - V_MIN)
      V_MIN = 0.02, V_MAX = 0.5 in paper units (= 2 and 50 in Jude's ring units,
      where the ring has length N = 100 instead of L = 1).
      Grid axes: x = rho = eps_up / eps_down (sets the target speed, the analogue
      of alpha_v), y = eps_down (sets the speed of change, the analogue of eps_v).
      At A_i = 1 the fixed point is v* = (rho V_MAX + V_MIN) / (rho + 1);
      rho = 1/3 gives v* = 0.14, the paper's v_init (T = L/v ~ 7).

The eps = 0 row (eps_v = 0, or eps_down = eps_up = 0) is frozen v = 0.14 for
both rules, i.e. the paper's bottom row; it is run once and copied across x.

Usage:
  RULE=glial  python Ring_figure7_myelin.py results_glial          run (resumable) + plot
  RULE=updown python Ring_figure7_myelin.py results_updown --plot  re-plot only
  SMOKE=1 RULE=updown python Ring_figure7_myelin.py /tmp/smoke     tiny pipeline test
"""
import os
import sys
import json
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
from numba import njit

RULE = os.environ.get("RULE", "glial")
SMOKE = os.environ.get("SMOKE") == "1"
assert RULE in ("glial", "updown"), RULE

N = 30 if SMOKE else 100
L = 1.0
OMEGA_MEAN = 1.0
OMEGA_STD = 0.1
DT = 0.01
T_STEPS = 600 if SMOKE else 19000
WINDOW = 100
EPS_S = 0.1
ALPHA_S = 1.0
V_INIT = 0.14

if RULE == "glial":
    V_MIN, V_MAX = 0.1, 1e4                     # paper floor, no ceiling (as in Fig 7)
    X_NAME, Y_NAME = r"$\alpha_v$", r"$\varepsilon_v$"
    X_VALUES = [0, 0.14, 0.5, 1, 2, 3, 4, 5, 6, 8, 10]
    Y_VALUES = [0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10]
    RULE_ID = 1
else:
    V_MIN, V_MAX = 0.02, 0.5                     # NEURON-derived 2 .. 50 in ring units
    X_NAME, Y_NAME = r"$\rho=\varepsilon_{up}/\varepsilon_{down}$", r"$\varepsilon_{down}$"
    X_VALUES = [0, 0.1, 0.2, 1 / 3, 0.5, 1, 2, 2.5, 5, 10, 20]
    Y_VALUES = [0.0, 0.005, 0.01, 0.02, 0.04, 0.06, 0.10]
    RULE_ID = 2
if SMOKE:
    X_VALUES, Y_VALUES = X_VALUES[:2], Y_VALUES[:2]

M_CANDIDATES = (0, 0.5, 1, 1.5, 2)
ERRATIC_THRESHOLD = 0.3
N_TRIALS = 3 if SMOKE else int(os.environ.get("N_TRIALS", "50"))
BASE_SEED = 5000                                 # same seeds as the pairwise rerun
N_WORKERS = max(1, os.cpu_count() or 1)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
OUTDIR = args[0] if args else f"results_{RULE}"
os.makedirs(OUTDIR, exist_ok=True)
TRIALS_FILE = os.path.join(OUTDIR, "trials.jsonl")


def xfmt(x):
    return "1/3" if abs(x - 1 / 3) < 1e-9 else f"{x:g}"


@njit(cache=True, fastmath=True)
def _run(theta0, omega, d, rule, px, py, t_steps, window, dt, eps_s, alpha_s,
         v_init, v_min, v_max, buf_len):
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
    dtheta = np.empty(n)
    A = np.zeros(n)
    plastic = py != 0.0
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
                for j in range(n):
                    if i == j:
                        continue
                    vij = v[i, j]
                    if rule == 1:      # glial single rate
                        dv = py * (px * a_i - vij)
                    else:              # myelination / demyelination, py = eps_down, px = rho
                        dv = px * py * a_i * (v_max - vij) - py * (vij - v_min)
                    vij += dt * dv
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
    return out, K, v, A


def ring_dist(n):
    idx = np.arange(n)
    raw = np.abs(idx[:, None] - idx[None, :]).astype(float)
    return (L / n) * np.minimum(raw, n - raw), np.minimum(raw, n - raw).astype(int)


def simulate(px, py, seed):
    rng = np.random.default_rng(seed)
    omega = rng.normal(OMEGA_MEAN, OMEGA_STD, N)
    theta0 = rng.uniform(0, 2 * np.pi, N)
    d, _ = ring_dist(N)
    buf_len = int(np.ceil(d.max() / V_MIN / DT)) + 3
    return _run(theta0, omega, d, RULE_ID, float(px), float(py), T_STEPS, WINDOW, DT,
                EPS_S, ALPHA_S, V_INIT, V_MIN, V_MAX, buf_len)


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


def work(job):
    xi, yi, trial = job
    x, y = X_VALUES[xi], Y_VALUES[yi]
    win, K, v, A = simulate(x, y, BASE_SEED + trial)
    sc = scores(win)
    dphi = np.angle(np.mean(np.exp(1j * (win - win[:, :1])), axis=0))
    _, hops = ring_dist(N)
    off = ~np.eye(N, dtype=bool)
    v_by_dist = [float(v[(hops == h) & off].mean()) for h in range(1, N // 2 + 1)]
    return dict(xi=xi, yi=yi, trial=trial, x=x, y=y, rule=RULE, scores=sc,
                label_complex=classify(sc, "complex")[0],
                label_paper=classify(sc, "paper")[0],
                abs_dphi=[round(float(q), 3) for q in np.abs(dphi)],
                K_mean=float(K[off].mean()), v_mean=float(v[off].mean()),
                v_min=float(v[off].min()), v_max=float(v[off].max()),
                A_mean=float(A.mean()),
                v_by_dist=[round(q, 4) for q in v_by_dist])


def load():
    if not os.path.exists(TRIALS_FILE):
        return []
    with open(TRIALS_FILE) as f:
        return [json.loads(l) for l in f if l.strip()]


def run_sweep():
    done = {(d["xi"], d["yi"], d["trial"]) for d in load()}
    todo = [(xi, yi, t) for t in range(N_TRIALS) for yi in range(len(Y_VALUES))
            for xi in range(len(X_VALUES))
            if not (Y_VALUES[yi] == 0 and xi > 0) and (xi, yi, t) not in done]
    print(f"{RULE}: {len(done)} done, {len(todo)} to run on {N_WORKERS} workers", flush=True)
    t0 = time.time()
    with Pool(N_WORKERS) as pool, open(TRIALS_FILE, "a") as f:
        for n_new, r in enumerate(pool.imap_unordered(work, todo, chunksize=1), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n_new % 20 == 0 or n_new == len(todo):
                el = time.time() - t0
                print(f"[{n_new}/{len(todo)}] {el/60:.1f} min, ETA "
                      f"{el/n_new*(len(todo)-n_new)/60:.0f} min", flush=True)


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


PALETTE = {"0,s": "#3b4fa0", "0,d": "#e02020", "1,d": "#f2e22a", "1.5,d": "#8ec63f",
           "1,s": "#ff9f1c", "0.5,d": "#ff7fbf", "1.5,s": "#17a589",
           "2,s": "#7d3c98", "2,d": "#a569bd", "0.5,s": "#85c1e9", "erratic": "#999999"}


def grouped(trials):
    """(xi, yi) -> list of trials, with the frozen y = 0 row copied across x."""
    by = {}
    for d in trials:
        if Y_VALUES[d["yi"]] == 0:
            for xi in range(len(X_VALUES)):
                by.setdefault((xi, d["yi"]), []).append(d)
        else:
            by.setdefault((d["xi"], d["yi"]), []).append(d)
    for k in by:
        by[k].sort(key=lambda d: d["trial"])
    return by


def rule_title():
    if RULE == "glial":
        return r"glial myelin rule  $\dot v_{ij}=\varepsilon_v(\alpha_v A_i - v_{ij})$, $v\geq0.1$"
    return (r"myelination/demyelination  $\dot v_{ij}=\varepsilon_{up}A_i(v_{max}-v_{ij})"
            r"-\varepsilon_{down}(v_{ij}-v_{min})$, $v\in[0.02,0.5]$")


def plot_map(by, key, r2_mode, plt):
    res = {k: vote([d[key] for d in v]) for k, v in by.items()}
    with open(os.path.join(OUTDIR, f"voting_{r2_mode}.json"), "w") as f:
        json.dump([dict(x=X_VALUES[a], y=Y_VALUES[e], **r)
                   for (a, e), r in sorted(res.items())], f, indent=1)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    used = set()
    for (xi, yi), r in res.items():
        main = PALETTE.get(r["characteristic"] or "erratic", "#000000")
        used.add(r["characteristic"] or "erratic")
        ax.add_patch(plt.Rectangle((xi - .5, yi - .5), 1, 1, fc=main, ec="white", lw=0.5))
        disk = None
        if r["result"] == "erratic":
            disk = PALETTE["erratic"]
        elif r["result"] == "with_secondary":
            disk = PALETTE.get(r["secondary"], "#000000"); used.add(r["secondary"])
        elif r["result"] == "uncharacterizable":
            disk = "white"
        if disk:
            ax.plot(xi, yi, "o", ms=10, mfc=disk, mec="white", mew=1.5)
    ax.set_xlim(-.5, len(X_VALUES) - .5)
    ax.set_ylim(-.5, len(Y_VALUES) - .5)
    ax.set_xticks(range(len(X_VALUES)), [xfmt(a) for a in X_VALUES])
    ax.set_yticks(range(len(Y_VALUES)), [f"{e:g}" for e in Y_VALUES])
    ax.set_xlabel(X_NAME + " (non-uniform grid)")
    ax.set_ylabel(Y_NAME)
    n_tr = max(len(v) for v in by.values())
    ax.set_title(f"Fig. 7 protocol, {rule_title()}\n{n_tr} trials/point, r2 = {r2_mode}; "
                 "cell = characteristic, disk = secondary, white = uncharacterizable, gray = erratic",
                 fontsize=8.5)
    h = [plt.Line2D([0], [0], marker="s", color="w", ms=10, mfc=PALETTE.get(k, "#000"),
                    label="erratic" if k == "erratic" else f"{{{k}}}") for k in sorted(used)]
    ax.legend(handles=h, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    out = os.path.join(OUTDIR, f"fig7_map_{r2_mode}.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)
    for yi in range(len(Y_VALUES) - 1, -1, -1):
        row = []
        for xi in range(len(X_VALUES)):
            r = res.get((xi, yi))
            if r is None:
                row.append("--"); continue
            t = r["characteristic"] or "err"
            if r["result"] == "with_secondary":
                t += "/" + r["secondary"]
            elif r["result"] == "uncharacterizable":
                t += "?"
            elif r["result"] == "erratic":
                t = "erratic"
            row.append(t)
        print(f"y={Y_VALUES[yi]:<6g}| " + " ".join(f"{x:<11}" for x in row))
    return res


def plot_profile_grid(by, key, r2_mode, plt):
    """Every grid cell gets its phase profile |dphi_1,i|, laid out like the map:
    big dots = a trial carrying the majority label (colored by that label),
    gray dots = 4 other trials. Cell text = label counts and mean final v."""
    nx, ny = len(X_VALUES), len(Y_VALUES)
    fig, axes = plt.subplots(ny, nx, figsize=(1.9 * nx, 1.65 * ny), sharex=True, sharey=True)
    rng = np.random.default_rng(0)
    for yi in range(ny):
        for xi in range(nx):
            ax = axes[ny - 1 - yi, xi]
            ts = by.get((xi, yi), [])
            if not ts:
                ax.axis("off"); continue
            cnt = Counter(d[key] for d in ts)
            maj = cnt.most_common(1)[0][0]
            rep = next(d for d in ts if d[key] == maj)
            others = [d for d in ts if d is not rep]
            for d in rng.choice(others, size=min(4, len(others)), replace=False) if others else []:
                ax.plot(np.arange(1, N + 1), d["abs_dphi"], ".", ms=1, color="0.75")
            ax.plot(np.arange(1, N + 1), rep["abs_dphi"], ".", ms=2.2,
                    color=PALETTE.get(maj, "k") if maj not in ("1,d",) else "#b5a400")
            txt = " ".join(f"{k}:{v}" for k, v in cnt.most_common(2))
            vm = np.mean([d["v_mean"] for d in ts])
            ax.text(0.02, 0.98, txt, transform=ax.transAxes, fontsize=5.5, va="top")
            ax.text(0.98, 0.02, f"v̄={vm:.2f}", transform=ax.transAxes, fontsize=5.5,
                    ha="right", va="bottom", color="0.3")
            ax.set_ylim(-0.15, np.pi + 0.15)
            ax.set_yticks([0, np.pi / 2, np.pi], ["0", "π/2", "π"], fontsize=6)
            ax.set_xticks([1, 50, 100], ["1", "50", "100"], fontsize=6)
            if yi == 0:
                ax.set_xlabel(f"{xfmt(X_VALUES[xi])}", fontsize=8)
            if xi == 0:
                ax.set_ylabel(f"{Y_VALUES[yi]:g}", fontsize=8)
    fig.supxlabel(X_NAME + "   (each panel: |Δφ₁,ᵢ| vs oscillator i)", fontsize=10)
    fig.supylabel(Y_NAME, fontsize=10)
    fig.suptitle(f"Phase-offset profiles over the whole Fig. 7 grid: {rule_title()}\n"
                 f"colored dots = a trial with the majority label (r2 = {r2_mode}); gray = 4 other seeds; "
                 "top-left = top-2 label counts; v̄ = mean final speed", fontsize=9)
    plt.tight_layout(rect=(0.01, 0.01, 1, 0.96))
    out = os.path.join(OUTDIR, f"fig7_profile_grid_{r2_mode}.png")
    plt.savefig(out, dpi=170)
    plt.close(fig)
    print("saved", out)


def plot_profile_points(by, key, r2_mode, plt, points):
    """Larger panels for chosen points, like the paper's Fig. 7b-e, with the final
    v-vs-distance profile under each so the myelin pattern is visible too."""
    n = len(points)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(2 * rows, cols, figsize=(3.6 * cols, 4.4 * rows),
                             gridspec_kw=dict(height_ratios=[2.2, 1] * rows), squeeze=False)
    rng = np.random.default_rng(1)
    for p, (xi, yi) in enumerate(points):
        ax = axes[2 * (p // cols), p % cols]
        axv = axes[2 * (p // cols) + 1, p % cols]
        ts = by.get((xi, yi), [])
        if not ts:
            ax.axis("off"); axv.axis("off"); continue
        cnt = Counter(d[key] for d in ts)
        maj = cnt.most_common(1)[0][0]
        rep = next(d for d in ts if d[key] == maj)
        others = [d for d in ts if d is not rep]
        for d in rng.choice(others, size=min(5, len(others)), replace=False):
            ax.plot(np.arange(1, N + 1), d["abs_dphi"], ".", ms=2, color="0.75")
        col = PALETTE.get(maj, "k") if maj != "1,d" else "#b5a400"
        ax.plot(np.arange(1, N + 1), rep["abs_dphi"], ".", ms=4, color=col)
        ax.set_ylim(-0.1, np.pi + 0.1)
        ax.set_yticks([0, np.pi / 2, np.pi], ["0", "π/2", "π"])
        top = ", ".join(f"{{{k}}}:{v}" for k, v in cnt.most_common(3))
        ax.set_title(f"{X_NAME}={xfmt(X_VALUES[xi])}, {Y_NAME}={Y_VALUES[yi]:g}\n"
                     f"rep {{{maj}}} (trial {rep['trial']});  {top}", fontsize=7.5)
        ax.set_xlabel("oscillator index i", fontsize=7)
        if p % cols == 0:
            ax.set_ylabel("|Δφ₁,ᵢ|")
        hops = np.arange(1, N // 2 + 1)
        allv = np.array([d["v_by_dist"] for d in ts])
        axv.fill_between(hops, allv.min(0), allv.max(0), color="0.85", lw=0)
        axv.plot(hops, rep["v_by_dist"], color=col, lw=1.5)
        axv.axhline(V_INIT, color="0.5", ls=":", lw=0.8)
        axv.set_xlabel("ring distance (hops)", fontsize=7)
        axv.tick_params(labelsize=6)
        axv.set_ylim(0, max(0.2, float(allv.max()) * 1.1))
        if p % cols == 0:
            axv.set_ylabel("final v", fontsize=7)
    for q in range(n, rows * cols):
        axes[2 * (q // cols), q % cols].axis("off")
        axes[2 * (q // cols) + 1, q % cols].axis("off")
    fig.suptitle(f"Profile points, {rule_title()}\n"
                 "top: |Δφ₁,ᵢ| (last 100 steps); colored = majority-label trial, gray = 5 other seeds;  "
                 "bottom: final v vs distance (line = same trial, band = range over trials, dotted = v_init 0.14)",
                 fontsize=8.5)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(OUTDIR, f"fig7_profile_points_{r2_mode}.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def choose_points(res):
    """Frozen row, every distinct majority label once, plus a sweep along the
    middle row so the transition with x is visible."""
    pts = [(0, 0)]
    seen = set()
    for (xi, yi), r in sorted(res.items(), key=lambda kv: (-kv[0][1], kv[0][0])):
        lab = (r["characteristic"], r["result"])
        if yi > 0 and lab not in seen:
            seen.add(lab); pts.append((xi, yi))
    mid = len(Y_VALUES) // 2
    for xi in range(len(X_VALUES)):
        if (xi, mid) not in pts:
            pts.append((xi, mid))
    return pts[:16]


def plot_all():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    trials = load()
    by = grouped(trials)
    for mode in ("paper", "complex"):
        key = "label_complex" if mode == "complex" else "label_paper"
        res = plot_map(by, key, mode, plt)
        plot_profile_grid(by, key, mode, plt)
        plot_profile_points(by, key, mode, plt, choose_points(res))


if __name__ == "__main__":
    print(f"RULE={RULE} N={N} trials={N_TRIALS} v in [{V_MIN}, {V_MAX}] out={OUTDIR}", flush=True)
    if "--plot" not in sys.argv:
        run_sweep()
    plot_all()
