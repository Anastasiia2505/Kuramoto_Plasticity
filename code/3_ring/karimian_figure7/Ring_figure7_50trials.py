"""
Karimian et al. 2019 (arXiv 1902.06272), Figure 7 replication: Scenario III,
dynamic coupling K_ij (Eq. 4) and dynamic conduction velocity v_ij (Eq. 5)
on a ring of N = 100 Kuramoto oscillators with distance-dependent delays.

Protocol (paper, Sec. II.B.3 and Tables I/II):
  N = 100, L = 1, omega ~ N(1, 0.01) (read as variance -> std 0.1), uniform initial phases,
  K_ij(0) = alpha_s = 1, eps_s = 0.1, v_ij(0) = 0.14 (T ~ 7), v >= 0.1,
  forward Euler, dt = 0.01, 1000 non-interacting steps then 19000 coupled steps,
  50 trials per grid point, states read from the last 100 steps,
  candidate modes m in {0, 0.5, 1, 1.5, 2} with both signs, pick max of r1 / r2,
  ensemble vote: characteristic >= 70 %, secondary >= 50 % of the rest,
  otherwise uncharacterizable; erratic when single trials are not characterizable.

Changes relative to Ring_figure7_15trials.py:
  1. 50 trials per point instead of 15.
  2. alpha_v grid includes 0.14 (the paper's erratic column) and points below 1.
  3. Bug fix: theta(t) is written to the delay buffer BEFORE delayed phases are
     read. The old code wrote it afterwards, so every connection whose delay
     rounded to 0 steps (v > 2 for nearest neighbours) actually read a phase
     from ~5 time units in the past instead of the present.
  4. Delays can optionally use linear interpolation between steps (INTERP=1).
  5. Every trial stores all r1/r2 scores for both r2 definitions and the
     time-averaged phase-offset profile |dphi_1,i|, so the map can be
     reclassified later without rerunning (python ... --plot).
  6. Numba kernel: about 7 s per trial instead of ~60 s.

Usage:
  python Ring_figure7_50trials.py [outdir]            run (resumable) + plot
  python Ring_figure7_50trials.py [outdir] --plot     re-plot from saved trials
  SMOKE=1 python Ring_figure7_50trials.py /tmp/smoke  tiny pipeline test
Env: R2=complex|paper picks the r2 definition used for the plotted labels
     (complex: |<e^{2i.}> - <e^{i.}>^2|, paper: | |<e^{2i.}>| - |<e^{i.}>| |, Niyogi & English Eq. 8).
"""
import os
import sys
import json
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
from numba import njit

SMOKE = os.environ.get("SMOKE") == "1"
INTERP = os.environ.get("INTERP") == "1"
R2_MODE = os.environ.get("R2", "complex")

N = 30 if SMOKE else 100
L = 1.0
OMEGA_MEAN = 1.0
OMEGA_STD = float(os.environ.get("OMEGA_STD", "0.1"))
DT = 0.01
T_STEPS = 600 if SMOKE else 19000
WINDOW = 100
EPS_S = 0.1
ALPHA_S = 1.0
V_INIT = 0.14
V_MIN = 0.1

M_CANDIDATES = (0, 0.5, 1, 1.5, 2)
ERRATIC_THRESHOLD = 0.3

N_TRIALS = 3 if SMOKE else 50
BASE_SEED = 5000
ALPHA_V_VALUES = [0, 2] if SMOKE else [0, 0.14, 0.5, 1, 2, 3, 4, 5, 6, 8, 10]
EPS_V_VALUES = [0.0, 0.05] if SMOKE else [0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10]
N_WORKERS = max(1, os.cpu_count() or 1)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
OUTDIR = args[0] if args else "fig7_50trials_out"
os.makedirs(OUTDIR, exist_ok=True)
TRIALS_FILE = os.path.join(OUTDIR, "trials.jsonl")


@njit(cache=True, fastmath=True)
def _run(theta0, omega, d, alpha_v, eps_v, t_steps, window, dt, eps_s, alpha_s,
         v_init, v_min, buf_len, interp):
    n = theta0.shape[0]
    K = np.full((n, n), alpha_s)
    v = np.full((n, n), v_init)
    for i in range(n):
        K[i, i] = 0.0
    buf = np.empty((buf_len, n))
    # history = the paper's non-interacting warm-up (oscillators run freely)
    for k in range(buf_len):
        for i in range(n):
            buf[k, i] = theta0[i] + omega[i] * (k - buf_len + 1) * dt
    theta = theta0.copy()
    out = np.empty((window, n))
    dtheta = np.empty(n)
    for t in range(t_steps):
        slot = t % buf_len
        for i in range(n):
            buf[slot, i] = theta[i]              # write first: zero delay reads theta(t)
        for i in range(n):
            acc = 0.0
            for j in range(n):
                if i == j:
                    continue
                s = d[i, j] / v[i, j] / dt
                if interp:
                    k0 = int(np.floor(s))
                    fr = s - k0
                    if k0 >= buf_len - 1:
                        k0 = buf_len - 2
                        fr = 1.0
                    thd = ((1.0 - fr) * buf[(slot - k0) % buf_len, j]
                           + fr * buf[(slot - k0 - 1) % buf_len, j])
                else:
                    k0 = int(np.floor(s + 0.5))
                    if k0 > buf_len - 1:
                        k0 = buf_len - 1
                    thd = buf[(slot - k0) % buf_len, j]
                diff = theta[i] - thd                          # phi_i(t) - phi_j(t - tau_ij)
                cd = np.cos(diff)
                acc -= K[i, j] * np.sin(diff)                  # Eq. 1
                K[i, j] += dt * eps_s * (alpha_s * cd - K[i, j])   # Eq. 4
                if eps_v != 0.0:
                    vn = v[i, j] + dt * eps_v * (alpha_v * cd - v[i, j])  # Eq. 5
                    v[i, j] = vn if vn > v_min else v_min
            dtheta[i] = omega[i] + acc / n
        for i in range(n):
            theta[i] += dt * dtheta[i]
        if t >= t_steps - window:
            for i in range(n):
                out[t - (t_steps - window), i] = theta[i]
    return out, K, v


def ring_dist(n):
    idx = np.arange(n)
    raw = np.abs(idx[:, None] - idx[None, :]).astype(float)
    return (L / n) * np.minimum(raw, n - raw)


def simulate(alpha_v, eps_v, seed):
    rng = np.random.default_rng(seed)
    omega = rng.normal(OMEGA_MEAN, OMEGA_STD, N)
    theta0 = rng.uniform(0, 2 * np.pi, N)
    d = ring_dist(N)
    buf_len = int(np.ceil(d.max() / V_MIN / DT)) + 3
    return _run(theta0, omega, d, float(alpha_v), float(eps_v), T_STEPS, WINDOW, DT,
                EPS_S, ALPHA_S, V_INIT, V_MIN, buf_len, INTERP)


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


def classify(sc, r2_mode=R2_MODE):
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
    ai, ei, trial = job
    a, e = ALPHA_V_VALUES[ai], EPS_V_VALUES[ei]
    win, K, v = simulate(a, e, BASE_SEED + trial)
    sc = scores(win)
    dphi = np.angle(np.mean(np.exp(1j * (win - win[:, :1])), axis=0))
    return dict(ai=ai, ei=ei, trial=trial, alpha_v=a, eps_v=e, scores=sc,
                label_complex=classify(sc, "complex")[0],
                label_paper=classify(sc, "paper")[0],
                abs_dphi=[round(float(x), 3) for x in np.abs(dphi)],
                K_mean=float(K.mean()), v_mean=float(v.mean()), v_max=float(v.max()))


def load():
    if not os.path.exists(TRIALS_FILE):
        return []
    with open(TRIALS_FILE) as f:
        return [json.loads(l) for l in f if l.strip()]


def run_sweep():
    done = {(d["ai"], d["ei"], d["trial"]) for d in load()}
    # eps_v = 0 means v never changes, so alpha_v is irrelevant: run that row once
    todo = [(ai, ei, t) for t in range(N_TRIALS) for ei in range(len(EPS_V_VALUES))
            for ai in range(len(ALPHA_V_VALUES))
            if not (EPS_V_VALUES[ei] == 0 and ai > 0) and (ai, ei, t) not in done]
    print(f"{len(done)} done, {len(todo)} to run on {N_WORKERS} workers", flush=True)
    t0 = time.time()
    with Pool(N_WORKERS) as pool, open(TRIALS_FILE, "a") as f:
        for n_new, r in enumerate(pool.imap_unordered(work, todo), 1):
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
        # an erratic majority among the rest is drawn as a gray disk, as in the paper
        return dict(result="with_secondary", characteristic=ch, secondary=sec, **base)
    return dict(result="uncharacterizable", characteristic=ch, secondary=None, **base)


PALETTE = {"0,s": "#3b4fa0", "0,d": "#e02020", "1,d": "#f2e22a", "1.5,d": "#8ec63f",
           "1,s": "#ff9f1c", "0.5,d": "#ff7fbf", "1.5,s": "#17a589",
           "2,s": "#7d3c98", "2,d": "#a569bd", "0.5,s": "#85c1e9", "erratic": "#999999"}


def plot(r2_mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    trials = load()
    key = "label_complex" if r2_mode == "complex" else "label_paper"
    by = {}
    for d in trials:
        eis = [d["ei"]]
        if EPS_V_VALUES[d["ei"]] == 0:               # copy the eps_v = 0 row across alpha_v
            for ai in range(len(ALPHA_V_VALUES)):
                by.setdefault((ai, d["ei"]), []).append(d[key])
            continue
        by.setdefault((d["ai"], d["ei"]), []).append(d[key])
    res = {k: vote(v) for k, v in by.items()}
    with open(os.path.join(OUTDIR, f"voting_{r2_mode}.json"), "w") as f:
        json.dump([dict(alpha_v=ALPHA_V_VALUES[a], eps_v=EPS_V_VALUES[e], **r)
                   for (a, e), r in sorted(res.items())], f, indent=1)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    used = set()
    for (ai, ei), r in res.items():
        main = PALETTE.get(r["characteristic"] or "erratic", "#000000")
        used.add(r["characteristic"] or "erratic")
        ax.add_patch(plt.Rectangle((ai - .5, ei - .5), 1, 1, fc=main, ec="white", lw=0.5))
        disk = None
        if r["result"] == "erratic":
            disk = PALETTE["erratic"]
        elif r["result"] == "with_secondary":
            disk = PALETTE.get(r["secondary"], "#000000"); used.add(r["secondary"])
        elif r["result"] == "uncharacterizable":
            disk = "white"
        if disk:
            ax.plot(ai, ei, "o", ms=10, mfc=disk, mec="white", mew=1.5)
    ax.set_xlim(-.5, len(ALPHA_V_VALUES) - .5)
    ax.set_ylim(-.5, len(EPS_V_VALUES) - .5)
    ax.set_xticks(range(len(ALPHA_V_VALUES)), [str(a) for a in ALPHA_V_VALUES])
    ax.set_yticks(range(len(EPS_V_VALUES)), [f"{e:.2f}" for e in EPS_V_VALUES])
    ax.set_xlabel(r"$\alpha_v$ (non-uniform grid)")
    ax.set_ylabel(r"$\varepsilon_v$")
    ax.set_title(f"Karimian Fig. 7 replication, {N_TRIALS} trials/point, r2 = {r2_mode}\n"
                 "cell = characteristic, disk = secondary, white = uncharacterizable, gray = erratic",
                 fontsize=9)
    h = [plt.Line2D([0], [0], marker="s", color="w", ms=10, mfc=PALETTE.get(k, "#000"),
                    label="erratic" if k == "erratic" else f"{{{k}}}") for k in sorted(used)]
    ax.legend(handles=h, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    out = os.path.join(OUTDIR, f"fig7_map_{r2_mode}.png")
    plt.savefig(out, dpi=150)
    print("saved", out)
    for ei in range(len(EPS_V_VALUES) - 1, -1, -1):
        row = []
        for ai in range(len(ALPHA_V_VALUES)):
            r = res.get((ai, ei))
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
        print(f"eps_v={EPS_V_VALUES[ei]:.2f} | " + " ".join(f"{x:<11}" for x in row))


if __name__ == "__main__":
    print(f"N={N} trials={N_TRIALS} omega_std={OMEGA_STD} interp={INTERP} out={OUTDIR}", flush=True)
    if "--plot" not in sys.argv:
        run_sweep()
    for mode in ("complex", "paper"):
        plot(mode)
