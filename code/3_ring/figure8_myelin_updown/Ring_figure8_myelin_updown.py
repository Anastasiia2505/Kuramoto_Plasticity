"""
Karimian et al. 2019 Figure 8 (pairwise structural connectivity K_ij when coupling
strength AND conduction velocity are dynamic), with the velocity rule replaced by
the myelination/demyelination split rule

    dv_ij/dt = eps_up * A_i(t) * (v_max - v_ij) - eps_down * (v_ij - v_min)
    A_i(t)   = | (1/N) sum_j K_ij(t) exp(i theta_j(t - tau_ij)) |

Figure 8 is not a new experiment: it is the K matrix of the Figure 7 runs,
averaged over the last 100 steps. So this script repeats every trial of
../figure7_myelin_updown/Ring_figure7_myelin_updown.py (same seeds, constants,
grid, classifier; delay buffer written BEFORE it is read) and keeps K.
Labels are checked against the saved Figure 7 trials by the plotting script.

For every trial: labels, phase profile and summary numbers of K  -> trials.jsonl
For the first trial of every label in every cell: full K, v and phases
                                                                 -> matrices/*.npz

Speed: the kernel buffers cos/sin of the phases instead of the phases, and stores
one speed per oscillator i. The second is exact, not an approximation: A_i does not
depend on j and all v_ij start at v0, so v_ij is the same for every j.

Usage (resumable):
  V_MAX=0.5 python Ring_figure8_myelin_updown.py results_vmax0.5
  V_MAX=5   python Ring_figure8_myelin_updown.py results_vmax5
Env: V_MIN, V_MAX (L = 1 units), N_TRIALS (default 50), OMEGA_STD (default 0.1).
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from numba import njit

N = 100
L = 1.0
OMEGA_MEAN, OMEGA_STD = 1.0, float(os.environ.get("OMEGA_STD", "0.1"))
DT = 0.01
T_STEPS = 19000
WINDOW = 100
EPS_S, ALPHA_S = 0.1, 1.0
V_INIT = 0.14
V_MIN = float(os.environ.get("V_MIN", "0.02"))
V_MAX = float(os.environ.get("V_MAX", "0.5"))
N_TRIALS = int(os.environ.get("N_TRIALS", "50"))
BASE_SEED = 5000
RHO_VALUES = [0, 0.14, 0.5, 1, 2, 3, 4, 5, 6, 8, 10]
EPS_V_VALUES = [0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10]
M_CANDIDATES = (0, 0.5, 1, 1.5, 2)
ERRATIC_THRESHOLD = 0.3

OUTDIR = sys.argv[1] if len(sys.argv) > 1 else f"results_vmax{V_MAX:g}"
TRIALS_FILE = os.path.join(OUTDIR, "trials.jsonl")
MATDIR = os.path.join(OUTDIR, "matrices")


@njit(cache=True, fastmath=True)
def _run(theta0, omega, d, rho, eps_v, t_steps, window, dt, eps_s, alpha_s,
         v_init, v_min, v_max, buf_len):
    n = theta0.shape[0]
    eps_up, eps_down = rho * eps_v, eps_v
    K = np.full((n, n), alpha_s)
    v = np.full(n, v_init)                        # v_ij = v[i] for every j, see docstring
    q = np.empty(n, dtype=np.int64)
    for i in range(n):
        K[i, i] = 0.0
    cbuf = np.empty((buf_len, n))
    sbuf = np.empty((buf_len, n))
    for k in range(buf_len):                      # uncoupled history
        for i in range(n):
            p = theta0[i] + omega[i] * (k - buf_len + 1) * dt
            cbuf[k, i] = np.cos(p)
            sbuf[k, i] = np.sin(p)
    theta = theta0.copy()
    out = np.empty((window, n))
    Ksum = np.zeros((n, n))
    vsum = np.zeros(n)
    dtheta = np.empty(n)
    for t in range(t_steps):
        slot = t % buf_len
        for i in range(n):                        # write first: zero delay reads theta(t)
            cbuf[slot, i] = np.cos(theta[i])
            sbuf[slot, i] = np.sin(theta[i])
        for i in range(n):
            ci, si = cbuf[slot, i], sbuf[slot, i]
            acc = zr = zi = 0.0
            vi = v[i]
            for j in range(n):                    # buffer row holding theta_j(t - tau_ij)
                k0 = min(int(d[i, j] / vi / dt + 0.5), buf_len - 1)
                q[j] = slot - k0 if slot >= k0 else slot - k0 + buf_len
            for j in range(n):
                if i == j:
                    continue
                cj, sj = cbuf[q[j], j], sbuf[q[j], j]
                acc -= K[i, j] * (si * cj - ci * sj)                       # Eq. 1
                zr += K[i, j] * cj
                zi += K[i, j] * sj
                K[i, j] += dt * eps_s * (alpha_s * (ci * cj + si * sj) - K[i, j])  # Eq. 4
            dtheta[i] = omega[i] + acc / n
            if eps_v != 0.0:
                a_i = np.sqrt(zr * zr + zi * zi) / n
                vn = vi + dt * (eps_up * a_i * (v_max - vi) - eps_down * (vi - v_min))
                v[i] = min(max(vn, v_min), v_max)
        for i in range(n):
            theta[i] += dt * dtheta[i]
        if t >= t_steps - window:
            for i in range(n):
                out[t - (t_steps - window), i] = theta[i]
                vsum[i] += v[i]
                for j in range(n):
                    Ksum[i, j] += K[i, j]
    return out, Ksum / window, vsum / window


def ring_dist(n):
    raw = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]).astype(float)
    return (L / n) * np.minimum(raw, n - raw)


def simulate(rho, eps_v, seed):
    rng = np.random.default_rng(seed)
    omega = rng.normal(OMEGA_MEAN, OMEGA_STD, N)
    theta0 = rng.uniform(0, 2 * np.pi, N)
    d = ring_dist(N)
    buf_len = int(np.ceil(d.max() / V_MIN / DT)) + 3
    return _run(theta0, omega, d, float(rho), float(eps_v), T_STEPS, WINDOW, DT,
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
    return "erratic" if best < ERRATIC_THRESHOLD else lab


def k_summary(K, offsets):
    """Numbers describing the K matrix (off-diagonal entries only)."""
    off = ~np.eye(N, dtype=bool)
    x = K[off]
    asym = np.abs(K - K.T)[off].mean()
    # two groups by phase: nearer the mean-field direction of 2*phi, or opposite it
    axis = np.angle(np.mean(np.exp(2j * offsets))) / 2
    side = np.cos(offsets - axis) >= 0
    if side.sum() < N / 2:
        side = ~side
    same = (side[:, None] == side[None, :]) & off
    diff = side[:, None] != side[None, :]
    # mean K at each signed ring offset (i - j) mod N: stripes show up here
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % N
    by_off = np.array([K[idx == h].mean() for h in range(1, N)])
    return dict(K_mean=float(x.mean()), K_abs=float(np.abs(x).mean()),
                frac_pos=float((x > 0.5).mean()), frac_neg=float((x < -0.5).mean()),
                frac_weak=float((np.abs(x) < 0.3).mean()), asym=float(asym),
                minority=int((~side).sum()), K_within=float(K[same].mean()),
                K_between=float(K[diff].mean()) if diff.any() else None,
                K_by_offset=[round(float(z), 3) for z in by_off])


def work(job):
    ri, ei, trial = job
    rho, e = RHO_VALUES[ri], EPS_V_VALUES[ei]
    win, K, v = simulate(rho, e, BASE_SEED + trial)
    sc = scores(win)
    offsets = np.angle(np.mean(np.exp(1j * (win - win[:, :1])), axis=0))
    lab = classify(sc, "paper")
    rec = dict(ri=ri, ei=ei, trial=trial, rho=rho, eps_v=e,
               label_paper=lab, label_complex=classify(sc, "complex"),
               r1_0=sc["0|1"]["r1"], v_mean=float(v.mean()),
               offsets=[round(float(x), 3) for x in offsets], **k_summary(K, offsets))
    return rec, K.astype(np.float32), v.astype(np.float32)


def load():
    if not os.path.exists(TRIALS_FILE):
        return []
    with open(TRIALS_FILE) as f:
        return [json.loads(s) for s in f if s.strip()]


def matrix_file(ri, ei, label):
    return os.path.join(MATDIR, f"r{ri:02d}_e{ei}_{label.replace(',', '')}.npz")


def main():
    os.makedirs(MATDIR, exist_ok=True)
    done = {(d["ri"], d["ei"], d["trial"]) for d in load()}
    todo = [(ri, ei, t) for t in range(N_TRIALS) for ei in range(len(EPS_V_VALUES))
            for ri in range(len(RHO_VALUES))
            if not (EPS_V_VALUES[ei] == 0 and ri > 0) and (ri, ei, t) not in done]
    print(f"v in [{V_MIN}, {V_MAX}]: {len(done)} done, {len(todo)} to run", flush=True)
    t0 = time.time()
    with Pool() as pool, open(TRIALS_FILE, "a") as f:
        # ordered imap, so the stored matrix is the lowest-numbered trial of its label
        for n, (r, K, v) in enumerate(pool.imap(work, todo), 1):
            path = matrix_file(r["ri"], r["ei"], r["label_paper"])
            if not os.path.exists(path):
                np.savez_compressed(path, K=K, v=v, offsets=np.array(r["offsets"]),
                                    trial=r["trial"], rho=r["rho"], eps_v=r["eps_v"],
                                    label=r["label_paper"])
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 100 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"[{n}/{len(todo)}] {el/60:.1f} min, ETA "
                      f"{el/n*(len(todo)-n)/60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
