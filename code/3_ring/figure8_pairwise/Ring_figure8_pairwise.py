r"""
Karimian et al. 2019 (arXiv 1902.06272), Figure 8 replication: pairwise structural
connectivity K_ij when coupling strength (Eq. 4) and conduction velocity (Eq. 5, the
paper's own pairwise Hebbian rule) are both dynamic (Scenario III).

Figure 8 is the Figure 7 experiment with a different observable: panel a is the same
state map, panels b-e show K_ij averaged over the last 100 steps for one example of
each state. This script reruns the Figure 7 protocol and records K_ij, v_ij, the
functional connectivity D_ij (Eq. 8) and the phase profile |dphi_1,i| of every trial.

    dtheta_i/dt = omega_i - (1/N) sum_j K_ij sin(theta_i(t) - theta_j(t - tau_ij)),  tau_ij = d_ij / v_ij
    dK_ij/dt = eps_s (alpha_s cos(theta_i(t) - theta_j(t - tau_ij)) - K_ij)
    dv_ij/dt = eps_v (alpha_v cos(theta_i(t) - theta_j(t - tau_ij)) - v_ij),         v_ij >= 0.1

Grid. The paper's main-text Figures 7-10 label the alpha_v axis 0..10, but the full
matrices in its supplement (Fig. S3a-e) label the same 11 columns 0.0..1.0. This grid
covers the supplement's axis (0..1 in steps of 0.1) plus the 0.14 of the text.

omega spread. The paper gives omega ~ N(1, 0.01). We read 0.01 as a standard deviation,
which gives the clean stripes and profiles of the paper's Figures 7 and 8. Our Figure 7
reruns read it as a variance (sd 0.1); that version is
  OMEGA_STD=0.1 ALPHA_V=0,0.1,0.14,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1,2,5,10 \
      python Ring_figure8_pairwise.py results_sd0.1_50trials

Same protocol, seeds and classifier as ../figure7/Ring_figure7_50trials.py, including
theta(t) being written to the delay buffer BEFORE delayed phases are read. The buffer
holds cos/sin of past phases, so the inner loop needs no trig calls.

Usage:
  python Ring_figure8_pairwise.py [outdir]              run the sweep (resumable)
  python Ring_figure8_pairwise_plots.py [outdir]        maps, K_ij figures, phase profiles
  SMOKE=1 python Ring_figure8_pairwise.py /tmp/smoke    tiny pipeline test
Env: N_TRIALS (default 50), OMEGA_STD (default 0.01), ALPHA_V (comma-separated grid).
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from numba import njit

SMOKE = os.environ.get("SMOKE") == "1"

N = 100
L = 1.0
OMEGA_MEAN = 1.0
OMEGA_STD = float(os.environ.get("OMEGA_STD", "0.01"))  # see "omega spread" above
DT = 0.01
T_STEPS = 600 if SMOKE else 19000
WINDOW = 100
EPS_S = 0.1
ALPHA_S = 1.0
V_INIT = 0.14
V_MIN = 0.1
BASE_SEED = 5000
N_TRIALS = 2 if SMOKE else int(os.environ.get("N_TRIALS", "50"))

ALPHA_V_VALUES = [0, 0.1, 0.14, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
EPS_V_VALUES = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]
if os.environ.get("ALPHA_V"):
    ALPHA_V_VALUES = [float(a) for a in os.environ["ALPHA_V"].split(",")]
if SMOKE:
    ALPHA_V_VALUES, EPS_V_VALUES = [0, 0.3], [0.0, 0.05]

M_CANDIDATES = (0, 0.5, 1, 1.5, 2)
ERRATIC_THRESHOLD = 0.3


@njit(cache=True, fastmath=True)
def _run(theta0, omega, d, alpha_v, eps_v, t_steps, window, dt, eps_s, alpha_s,
         v_init, v_min, buf_len):
    n = theta0.shape[0]
    K = np.full((n, n), alpha_s)
    v = np.full((n, n), v_init)
    for i in range(n):
        K[i, i] = 0.0
    K_avg = np.zeros((n, n))
    v_avg = np.zeros((n, n))
    bufc = np.empty((buf_len, n))
    bufs = np.empty((buf_len, n))
    for k in range(buf_len):                       # non-interacting warm-up history
        for i in range(n):
            ph = theta0[i] + omega[i] * (k - buf_len + 1) * dt
            bufc[k, i] = np.cos(ph)
            bufs[k, i] = np.sin(ph)
    theta = theta0.copy()
    out = np.empty((window, n))
    dtheta = np.empty(n)
    for t in range(t_steps):
        slot = t % buf_len
        for i in range(n):                         # write first: zero delay reads theta(t)
            bufc[slot, i] = np.cos(theta[i])
            bufs[slot, i] = np.sin(theta[i])
        for i in range(n):
            ci = bufc[slot, i]
            si = bufs[slot, i]
            acc = 0.0
            for j in range(n):
                if i == j:
                    continue
                k0 = int(np.floor(d[i, j] / v[i, j] / dt + 0.5))
                if k0 > buf_len - 1:
                    k0 = buf_len - 1
                row = (slot - k0) % buf_len
                cj = bufc[row, j]
                sj = bufs[row, j]
                cos_diff = ci * cj + si * sj
                acc -= K[i, j] * (si * cj - ci * sj)                      # Eq. 1
                K[i, j] += dt * eps_s * (alpha_s * cos_diff - K[i, j])    # Eq. 4
                if eps_v != 0.0:
                    vn = v[i, j] + dt * eps_v * (alpha_v * cos_diff - v[i, j])   # Eq. 5
                    v[i, j] = vn if vn > v_min else v_min
            dtheta[i] = omega[i] + acc / n
        for i in range(n):
            theta[i] += dt * dtheta[i]
        if t >= t_steps - window:
            for i in range(n):
                out[t - (t_steps - window), i] = theta[i]
                for j in range(n):
                    K_avg[i, j] += K[i, j] / window
                    v_avg[i, j] += v[i, j] / window
    return out, K_avg, v_avg


def ring_dist(n):
    idx = np.arange(n)
    raw = np.abs(idx[:, None] - idx[None, :]).astype(float)
    return (L / n) * np.minimum(raw, n - raw)


def simulate(alpha_v, eps_v, seed):
    """Return the last-window phases and window-averaged K and v."""
    rng = np.random.default_rng(seed)
    omega = rng.normal(OMEGA_MEAN, OMEGA_STD, N)
    theta0 = rng.uniform(0, 2 * np.pi, N)
    d = ring_dist(N)
    buf_len = int(np.ceil(d.max() / V_MIN / DT)) + 3
    return _run(theta0, omega, d, float(alpha_v), float(eps_v), T_STEPS, WINDOW, DT,
                EPS_S, ALPHA_S, V_INIT, V_MIN, buf_len)


def functional(win):
    """Eq. 8: D_ij = time average of cos(theta_i - theta_j) over the window."""
    z = np.exp(1j * win)
    return (z.T @ z.conj()).real / win.shape[0]


def abs_profile(win):
    return np.abs(np.angle(np.mean(np.exp(1j * (win - win[:, :1])), axis=0)))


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


def classify(sc, r2_mode="paper"):
    key2 = "r2c" if r2_mode == "complex" else "r2p"
    best, lab = -1.0, None
    for k, s in sc.items():
        m = k.split("|")[0]
        if s["r1"] > best:
            best, lab = s["r1"], f"{m},s"
        if s[key2] > best:
            best, lab = s[key2], f"{m},d"
    return "erratic" if best < ERRATIC_THRESHOLD else lab


def matrix_stats(K, v, D):
    """Numbers that describe the K_ij, v_ij and D_ij matrices of one trial."""
    n = K.shape[0]
    off = ~np.eye(n, dtype=bool)
    k, vv, dd = K[off], v[off], D[off]
    pos, neg = k > 0, k < 0
    i = np.arange(n)
    by_offset = [float(np.abs(K[i, (i + h) % n]).mean()) for h in range(1, n)]
    return dict(K_mean=float(k.mean()), K_neg_frac=float(neg.mean()),
                K_weak_frac=float((np.abs(k) < 0.2).mean()),
                K_strong_frac=float((np.abs(k) > 0.8).mean()),
                K_asym=float(np.abs(K - K.T)[off].mean() / (2 * np.abs(k).mean())),
                D_mean=float(dd.mean()), KD_corr=float(np.corrcoef(k, dd)[0, 1]),
                v_mean=float(vv.mean()), v_max=float(vv.max()),
                v_Kpos=float(vv[pos].mean()) if pos.any() else None,
                v_Kneg=float(vv[neg].mean()) if neg.any() else None,
                absK_by_offset=[round(q, 3) for q in by_offset])


def work(job):
    ai, ei, trial = job
    a, e = ALPHA_V_VALUES[ai], EPS_V_VALUES[ei]
    win, K, v = simulate(a, e, BASE_SEED + trial)
    sc = scores(win)
    return dict(alpha_v=a, eps_v=e, trial=trial, seed=BASE_SEED + trial,
                label_paper=classify(sc, "paper"), label_complex=classify(sc, "complex"),
                scores={k: {q: round(x, 4) for q, x in s.items()} for k, s in sc.items()},
                abs_dphi=[round(float(x), 3) for x in abs_profile(win)],
                **matrix_stats(K, v, functional(win)))


def load(outdir):
    path = os.path.join(outdir, "trials.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "results_sd0.01_50trials"
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(dict(omega_mean=OMEGA_MEAN, omega_std=OMEGA_STD, n_trials=N_TRIALS, N=N,
                       alpha_v=ALPHA_V_VALUES, eps_v=EPS_V_VALUES), f, indent=1)
    done = {(d["alpha_v"], d["eps_v"], d["trial"]) for d in load(outdir)}
    # eps_v = 0 freezes v, so alpha_v is irrelevant there: run that row once
    todo = [(ai, ei, t) for t in range(N_TRIALS) for ei, e in enumerate(EPS_V_VALUES)
            for ai, a in enumerate(ALPHA_V_VALUES)
            if not (e == 0 and ai > 0) and (a, e, t) not in done]
    workers = os.cpu_count() or 1
    print(f"{len(done)} done, {len(todo)} to run on {workers} workers", flush=True)
    t0 = time.time()
    with Pool(workers) as pool, open(os.path.join(outdir, "trials.jsonl"), "a") as f:
        for k, r in enumerate(pool.imap_unordered(work, todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if k % 200 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"[{k}/{len(todo)}] {el / 60:.1f} min, ETA "
                      f"{el / k * (len(todo) - k) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
