import numpy as np
import matplotlib.pyplot as plt
import time

# ── Standalone phase-offset-profile tool. ───────────────────────────────
# Pulled out of ring_state_classification_sweep.py so you can add/change
# individual (model, eps, alpha) points and re-run WITHOUT re-running the
# full (eps, alpha) grid sweep -- each point here costs one simulation run,
# not 16x12 of them.
#
# Edit POINTS_TO_ANALYZE at the bottom of the parameters section: each entry
# is one run. Mix models and (eps, alpha) values freely to compare across
# models at the same point, or across points for the same model.

# ── Fixed model parameters (must match ring_state_classification_sweep.py
#    if you want numbers to line up with that script's grid) ────────────
N          = 30
OMEGA_STD  = 0.1
DT         = 0.05
T_steps    = 12000
settle     = 2000
window_steps = 2000

Kc = np.sqrt(8 / np.pi) * OMEGA_STD
K_INIT_FRAC = 1.0

V_MIN = 2.0
V_MAX = 50.0
v_init_fixed = 30.0

ONE_CLUSTER_R2    = 0.85
TWO_CLUSTER_R2_2  = 0.50
STATIC_VAR_TOL    = 0.01

MODEL_PARAMS = {
    "pairwise": {"EPS_V": 0.01, "ALPHA_V": 45.0},
    "glial":    {"EPS_V": 0.01, "ALPHA_V": 40.0},
    "myelin":   {"EPS_UP": 0.04, "EPS_DOWN": 0.04},
}
MODEL_LABELS = {
    "pairwise": "Pairwise-Hebbian",
    "glial":    "Glial (source-axon)",
    "myelin":   "Myelin up/down split",
}

# ── EDIT THIS LIST ────────────────────────────────────────────────────────
# One entry per run. "label" is optional (defaults to "model eps alpha").
POINTS_TO_ANALYZE = [
    {"model": "glial",    "eps": 0.00, "alpha": 1.5},

    {"model": "myelin",    "eps": 0.02, "alpha": 0.4},
    {"model": "myelin",    "eps": 0.02, "alpha": 0.5},
    {"model": "myelin",    "eps": 0.02, "alpha": 0.6},
    {"model": "myelin",    "eps": 0.02, "alpha": 0.7},
    {"model": "myelin",    "eps": 0.02, "alpha": 0.8},
    {"model": "myelin",    "eps": 0.02, "alpha": 0.9},
    {"model": "myelin",    "eps": 0.02, "alpha": 1.0},
    {"model": "myelin",    "eps": 0.02, "alpha": 1.1},
    {"model": "myelin",    "eps": 0.02, "alpha": 1.2},
    {"model": "myelin",    "eps": 0.02, "alpha": 1.3},
    {"model": "myelin",    "eps": 0.02, "alpha": 1.4},
    {"model": "myelin",    "eps": 0.02, "alpha": 1.5},

    {"model": "myelin",    "eps": 0.03, "alpha": 0.4},
    {"model": "myelin",    "eps": 0.03, "alpha": 0.5},
    {"model": "myelin",    "eps": 0.03, "alpha": 0.6},
    {"model": "myelin",    "eps": 0.03, "alpha": 0.7},
    {"model": "myelin",    "eps": 0.03, "alpha": 0.8},
    {"model": "myelin",    "eps": 0.03, "alpha": 0.9},
    {"model": "myelin",    "eps": 0.03, "alpha": 1.0},
    {"model": "myelin",    "eps": 0.03, "alpha": 1.1},
    {"model": "myelin",    "eps": 0.03, "alpha": 1.2},
    {"model": "myelin",    "eps": 0.03, "alpha": 1.3},
    {"model": "myelin",    "eps": 0.03, "alpha": 1.4},
    {"model": "myelin",    "eps": 0.03, "alpha": 1.5},

    {"model": "myelin",    "eps": 0.04, "alpha": 0.4},
    {"model": "myelin",    "eps": 0.04, "alpha": 0.5},
    {"model": "myelin",    "eps": 0.04, "alpha": 0.6},
    {"model": "myelin",    "eps": 0.04, "alpha": 0.7},
    {"model": "myelin",    "eps": 0.04, "alpha": 0.8},
    {"model": "myelin",    "eps": 0.04, "alpha": 0.9},
    {"model": "myelin",    "eps": 0.04, "alpha": 1.0},
    {"model": "myelin",    "eps": 0.04, "alpha": 1.1},
    {"model": "myelin",    "eps": 0.04, "alpha": 1.2},
    {"model": "myelin",    "eps": 0.04, "alpha": 1.3},
    {"model": "myelin",    "eps": 0.04, "alpha": 1.4},
    {"model": "myelin",    "eps": 0.04, "alpha": 1.5},

    {"model": "myelin",    "eps": 0.05, "alpha": 0.4},
    {"model": "myelin",    "eps": 0.05, "alpha": 0.5},
    {"model": "myelin",    "eps": 0.05, "alpha": 0.6},
    {"model": "myelin",    "eps": 0.05, "alpha": 0.7},
    {"model": "myelin",    "eps": 0.05, "alpha": 0.8},
    {"model": "myelin",    "eps": 0.05, "alpha": 0.9},
    {"model": "myelin",    "eps": 0.05, "alpha": 1.0},
    
    {"model": "myelin",    "eps": 0.06, "alpha": 0.4},
    {"model": "myelin",    "eps": 0.06, "alpha": 0.5},
    {"model": "myelin",    "eps": 0.06, "alpha": 0.6},
    {"model": "myelin",    "eps": 0.06, "alpha": 0.7},
    {"model": "myelin",    "eps": 0.06, "alpha": 0.8},
    {"model": "myelin",    "eps": 0.06, "alpha": 0.9},
    {"model": "myelin",    "eps": 0.06, "alpha": 1.0},

    {"model": "myelin",    "eps": 0.07, "alpha": 0.4},
    {"model": "myelin",    "eps": 0.07, "alpha": 0.5},
    {"model": "myelin",    "eps": 0.07, "alpha": 0.6},
    {"model": "myelin",    "eps": 0.07, "alpha": 0.7},
    {"model": "myelin",    "eps": 0.07, "alpha": 0.8},
    {"model": "myelin",    "eps": 0.07, "alpha": 0.9},
    {"model": "myelin",    "eps": 0.07, "alpha": 1.0},

    {"model": "myelin",    "eps": 0.08, "alpha": 0.4},
    {"model": "myelin",    "eps": 0.08, "alpha": 0.5},
    {"model": "myelin",    "eps": 0.08, "alpha": 0.6},
    {"model": "myelin",    "eps": 0.08, "alpha": 0.7},
    {"model": "myelin",    "eps": 0.08, "alpha": 0.8},
    {"model": "myelin",    "eps": 0.08, "alpha": 0.9},
    {"model": "myelin",    "eps": 0.08, "alpha": 1.0},

    {"model": "myelin",    "eps": 0.09, "alpha": 0.4},
    {"model": "myelin",    "eps": 0.09, "alpha": 0.5},
    {"model": "myelin",    "eps": 0.09, "alpha": 0.6},
    {"model": "myelin",    "eps": 0.09, "alpha": 0.7},
    {"model": "myelin",    "eps": 0.09, "alpha": 0.8},
    {"model": "myelin",    "eps": 0.09, "alpha": 0.9},
    {"model": "myelin",    "eps": 0.09, "alpha": 1.0},

    {"model": "myelin",    "eps": 1.0, "alpha": 0.4},
    {"model": "myelin",    "eps": 1.0, "alpha": 0.5},
    {"model": "myelin",    "eps": 1.0, "alpha": 0.6},
    {"model": "myelin",    "eps": 1.0, "alpha": 0.7},
    {"model": "myelin",    "eps": 1.0, "alpha": 0.8},
    {"model": "myelin",    "eps": 1.0, "alpha": 0.9},
    {"model": "myelin",    "eps": 1.0, "alpha": 1.0},
    
]
OUTPUT_FILENAME = "ring_profile_points_myelin_2up_2down.png"
POINTS_PER_ROW = 4   # wraps to a new row after this many panels

# ── Ring geometry (shared) ────────────────────────────────────────────────
idx = np.arange(N)
dist = np.abs(idx[:, None] - idx[None, :])
dist = np.minimum(dist, N - dist).astype(float)
dist_safe = dist.copy()
np.fill_diagonal(dist_safe, 1.0)
col_idx = np.arange(N)[None, :]

buffer_len = int(np.ceil((dist.max() / V_MIN) / DT)) + 1


def delay_steps_from_v(v_matrix):
    tau = dist_safe / v_matrix
    steps = np.round(tau / DT).astype(int)
    steps = np.clip(steps, 0, buffer_len - 1)
    np.fill_diagonal(steps, 0)
    return steps


def compute_dv(mode, vparams, K_local, diff, theta_delayed, v):
    if mode == "pairwise":
        dv = vparams["EPS_V"] * (vparams["ALPHA_V"] * np.cos(diff) - v)
        np.fill_diagonal(dv, 0)
        return dv
    Z_i = (K_local * np.exp(1j * theta_delayed)).sum(axis=1) / N
    A_i = np.abs(Z_i)
    if mode == "glial":
        dv = vparams["EPS_V"] * (vparams["ALPHA_V"] * A_i[:, None] - v)
    elif mode == "myelin":
        growth = vparams["EPS_UP"] * A_i[:, None] * (V_MAX - v)
        decay = vparams["EPS_DOWN"] * (v - V_MIN)
        dv = growth - decay
    else:
        raise ValueError(mode)
    np.fill_diagonal(dv, 0)
    return dv


def run_single(eps, alpha, mode, seed=42):
    vparams = MODEL_PARAMS[mode]
    rng = np.random.default_rng(seed)
    omega = rng.normal(0, OMEGA_STD, N)
    theta = rng.uniform(0, 2 * np.pi, N)
    K_init = K_INIT_FRAC * Kc
    K = np.abs(rng.normal(loc=K_init, scale=0.02 * K_init, size=(N, N))) if K_init > 0 else np.zeros((N, N))
    np.fill_diagonal(K, 0)

    v = np.full((N, N), v_init_fixed)
    np.fill_diagonal(v, 0)
    delay_steps = delay_steps_from_v(np.where(np.eye(N, dtype=bool), 1.0, v))

    buffer = np.zeros((buffer_len, N))
    for k in range(buffer_len):
        buffer[k] = theta + omega * (k - buffer_len) * DT

    theta_window = np.zeros((window_steps, N))
    r_window, r2_window = [], []
    w = 0

    for t in range(T_steps):
        slot = t % buffer_len
        row_idx = (slot - delay_steps) % buffer_len
        theta_delayed = buffer[row_idx, col_idx]

        diff = theta[:, None] - theta_delayed
        coupling = (K / N) * np.sin(-diff)
        dtheta = omega + coupling.sum(axis=1)

        dK = eps * (alpha * np.cos(diff) - K)
        np.fill_diagonal(dK, 0)

        dv = compute_dv(mode, vparams, K, diff, theta_delayed, v)

        buffer[slot] = theta.copy()
        theta = theta + DT * dtheta
        K = K + DT * dK
        v = np.clip(v + DT * dv, V_MIN, V_MAX)
        np.fill_diagonal(v, 0)
        delay_steps = delay_steps_from_v(np.where(np.eye(N, dtype=bool), 1.0, v))

        if t >= settle:
            z1 = np.mean(np.exp(1j * theta))
            z2 = np.mean(np.exp(2j * theta))
            if t >= T_steps - window_steps:
                theta_window[w] = theta
                r_window.append(np.abs(z1) ** 2)
                r2_window.append(np.abs(z2 - z1 ** 2))
                w += 1

    return theta_window, np.array(r_window), np.array(r2_window)


def classify_state(theta_window, r_window, r2_window):
    r_mean, r2_mean = r_window.mean(), r2_window.mean()

    if r_mean > ONE_CLUSTER_R2:
        clusters = 1
    elif r2_mean > TWO_CLUSTER_R2_2:
        clusters = 2
    else:
        clusters = 0

    rel = theta_window - theta_window[:, [0]]
    rel = np.angle(np.exp(1j * rel))
    mean_rel = np.angle(np.mean(np.exp(1j * rel), axis=0))
    abs_offset = np.abs(mean_rel)

    R_per_osc = np.abs(np.mean(np.exp(1j * rel), axis=0))
    circ_var = 1 - R_per_osc
    is_static = circ_var.mean() < STATIC_VAR_TOL
    state_type = "s" if is_static else "d"

    detrended = abs_offset - abs_offset.mean()
    fft_mag = np.abs(np.fft.rfft(detrended))
    fft_mag[0] = 0
    m_est = int(np.argmax(fft_mag)) if clusters > 0 else 0

    return dict(clusters=clusters, state_type=state_type, m_est=m_est,
                abs_offset=abs_offset, r_mean=r_mean, r2_mean=r2_mean,
                circ_var_mean=circ_var.mean())


# ── Run every point, print a summary table, plot the profiles ───────────
if __name__ == "__main__":
    results = []
    t_start = time.time()
    for p in POINTS_TO_ANALYZE:
        mode, eps, alpha = p["model"], p["eps"], p["alpha"]
        theta_window, r_window, r2_window = run_single(eps, alpha, mode)
        res = classify_state(theta_window, r_window, r2_window)
        label = p.get("label", f"{MODEL_LABELS[mode]}\n" + fr"$\varepsilon$={eps:.3f}, $\alpha$={alpha:.2f}")
        results.append((label, res))
        print(f"[{mode}] eps={eps:.4f} alpha={alpha:.3f}: "
              f"clusters={res['clusters']} m={res['m_est']} type={res['state_type']} "
              f"r^2={res['r_mean']:.3f} r2^2={res['r2_mean']:.3f} "
              f"circ_var={res['circ_var_mean']:.4f}  ({time.time()-t_start:.0f}s elapsed)")

    n = len(results)
    n_cols = min(POINTS_PER_ROW, n)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.2 * n_rows), squeeze=False)

    for i, (label, res) in enumerate(results):
        ax = axes[i // n_cols, i % n_cols]
        ax.plot(np.arange(1, N + 1), res["abs_offset"], ".", ms=3, color="#2a78d6")
        ax.set_ylim(0, np.pi)
        ax.set_yticks([0, np.pi / 2, np.pi])
        ax.set_yticklabels(["0", r"$\pi/2$", r"$\pi$"])
        ax.set_title(f"{label}\n{res['clusters']}cl, m={res['m_est']}, {res['state_type']}", fontsize=8)
        ax.set_xlabel("oscillator index", fontsize=8)
        if i % n_cols == 0:
            ax.set_ylabel(r"$|\Delta\varphi_{1,i}|$", fontsize=9)

    # hide any unused panels
    for j in range(n, n_rows * n_cols):
        axes[j // n_cols, j % n_cols].axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_FILENAME, dpi=150, bbox_inches="tight")
    print(f"\nSaved {OUTPUT_FILENAME}")