import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import time

# ── State-classification sweep, Figure-1a style, for THREE plasticity ───────
#    models (K always Hebbian; velocity rule varies):
#      1) pairwise  : v Hebbian, same functional form as K (pairwise phase
#                     coherence between i and its delayed partner j)
#      2) glial     : v relaxes toward a target set by oscillator i's own
#                     local K-weighted activity A_i(t), not the pair (i,j)
#      3) myelin    : v's growth (activity-gated, -> V_MAX) and decay
#                     (passive, -> V_MIN) modeled as SEPARATE processes
#
# Unlike the earlier heatmap sweeps (which average r^2/r2^2 over several
# seeds to map out SYNCHRONIZATION strength), this script does ONE run per
# grid point and CLASSIFIES the final state the way Timms & English's
# Figure 1a does: cluster count (1 or 2), static vs. drifting, and a spatial
# "mode" m describing how the phase-offset-vs-oscillator-index profile
# cycles. That classification is what you plug into a colored state map.
#
# CLASSIFIER IS A HEURISTIC, NOT A REPLICATION OF THE PAPER'S EXACT METHOD
# (which isn't published in algorithmic form). It uses:
#   - r^2, r2^2 (time-averaged over the last window) to call 1-cluster /
#     2-cluster / incoherent, with thresholds you can retune below.
#   - circular variance of each oscillator's phase offset from oscillator 0,
#     averaged over the same window, to call static vs. drifting.
#   - the dominant spatial frequency (FFT across oscillator index) of the
#     time-averaged |phase offset from oscillator 0| profile, to estimate
#     mode number m.
# Sanity-check a handful of classified points against their phase-offset
# profile plots (produced below) before trusting the colored map at a
# glance -- the thresholds (ONE_CLUSTER_R2, TWO_CLUSTER_R2_2, STATIC_VAR_TOL)
# are the first thing to retune if points look misclassified.

# ── Fixed model parameters (shared across all 3 models) ─────────────────
N          = 100
OMEGA_STD  = 0.1
DT         = 0.05
T_steps    = 12000          # total integration steps
settle     = 2000           # discard before this step
window_steps = 2000         # steps at the END used for time-averaging / classification

Kc = np.sqrt(8 / np.pi) * OMEGA_STD
K_INIT_FRAC = 1.0           # which multiple of Kc to start K at, for every grid point

V_MIN = 2.0
V_MAX = 50.0
v_init_fixed = 30.0

# state-classification sweep grid (one run per point -- can afford more
# resolution than the multi-seed order-parameter heatmaps)
eps_values   = np.linspace(0, 0.15, 16)
alpha_values = np.linspace(0, 1.5, 12)

# representative (eps, alpha) points to also save phase-offset-profile plots
# for (like panels b-h in the reference figure) -- edit freely
PROFILE_POINTS = [
    (0.0,   0.5),
    (0.03,  0.5),
    (0.035,  0.5),
    (0.04,  0.5),
    (0.45,  0.5),
    (0.5,  0.5),
]

# classification thresholds -- retune if points look misclassified
ONE_CLUSTER_R2    = 0.85
TWO_CLUSTER_R2_2  = 0.50
STATIC_VAR_TOL    = 0.01    # circular variance of phase offset over the window

MODEL_PARAMS = {
    "pairwise": {"EPS_V": 0.01, "ALPHA_V": 45.0},
    "glial":    {"EPS_V": 0.01, "ALPHA_V": 40.0},
    "myelin":   {"EPS_UP": 0.02, "EPS_DOWN": 0.005},
}
MODEL_LABELS = {
    "pairwise": "Pairwise-Hebbian velocity",
    "glial":    "Glial (source-axon) velocity",
    "myelin":   "Myelin up/down split velocity",
}
MODELS_TO_RUN = ["pairwise", "glial", "myelin"]

# ── Ring geometry (shared) ────────────────────────────────────────────────
idx = np.arange(N)
dist = np.abs(idx[:, None] - idx[None, :])
dist = np.minimum(dist, N - dist).astype(float)
dist_safe = dist.copy()
np.fill_diagonal(dist_safe, 1.0)
col_idx = np.arange(N)[None, :]

max_dist = dist.max()
buffer_len = int(np.ceil((max_dist / V_MIN) / DT)) + 1
print(f"buffer_len = {buffer_len} (worst-case delay at V_MIN={V_MIN})")


def delay_steps_from_v(v_matrix):
    tau = dist_safe / v_matrix
    steps = np.round(tau / DT).astype(int)
    steps = np.clip(steps, 0, buffer_len - 1)
    np.fill_diagonal(steps, 0)
    return steps


def compute_dv(mode, vparams, K_local, diff, theta_delayed, v):
    """dv for the given velocity rule. Returns (dv, A_i_or_None)."""
    if mode == "pairwise":
        dv = vparams["EPS_V"] * (vparams["ALPHA_V"] * np.cos(diff) - v)
        np.fill_diagonal(dv, 0)
        return dv, None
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
    return dv, A_i


def run_single(eps, alpha, mode, seed=42):
    """Runs one simulation, returns theta history over the last
    `window_steps` steps plus r^2/r2^2 time series over that same window."""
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

        dv, _ = compute_dv(mode, vparams, K, diff, theta_delayed, v)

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
    """Returns dict with cluster count, static/drifting flag, mode estimate,
    and the time-averaged |phase offset from oscillator 0| profile."""
    r_mean, r2_mean = r_window.mean(), r2_window.mean()

    if r_mean > ONE_CLUSTER_R2:
        clusters = 1
    elif r2_mean > TWO_CLUSTER_R2_2:
        clusters = 2
    else:
        clusters = 0   # incoherent / unclassified

    rel = theta_window - theta_window[:, [0]]
    rel = np.angle(np.exp(1j * rel))                       # wrap to [-pi, pi]
    mean_rel = np.angle(np.mean(np.exp(1j * rel), axis=0))  # circular mean per oscillator
    abs_offset = np.abs(mean_rel)                            # |Delta phi_{1,i}|, shape (N,)

    # circular variance of each oscillator's offset over the window -> static/drifting
    R_per_osc = np.abs(np.mean(np.exp(1j * rel), axis=0))
    circ_var = 1 - R_per_osc
    is_static = circ_var.mean() < STATIC_VAR_TOL
    state_type = "s" if is_static else "d"

    # dominant spatial frequency of the offset profile across oscillator index
    detrended = abs_offset - abs_offset.mean()
    fft_mag = np.abs(np.fft.rfft(detrended))
    fft_mag[0] = 0
    m_est = int(np.argmax(fft_mag)) if clusters > 0 else 0

    return dict(clusters=clusters, state_type=state_type, m_est=m_est,
                abs_offset=abs_offset, r_mean=r_mean, r2_mean=r2_mean,
                circ_var_mean=circ_var.mean())


def state_code(result):
    """(clusters, m_est, type) tuple key -- NOT packed into a single int.
    m_est comes from an FFT peak over up to N/2 bins, so it is routinely
    >= 10; packing it into a decimal int (clusters*100 + m_est*10 + type)
    overflows into the "clusters" digit and produces nonsense labels like
    "4-cluster" when classify_state() only ever assigns 0/1/2. Use the
    tuple directly as the dict key instead."""
    if result["clusters"] == 0:
        return ("incoherent",)
    return (result["clusters"], result["m_est"], result["state_type"])


def run_model(mode):
    print(f"\n{'='*70}\nMODEL: {MODEL_LABELS[mode]}\n{'='*70}")
    codes = np.empty((len(alpha_values), len(eps_values)), dtype=object)
    details = {}
    t_start = time.time()

    for ai, alpha in enumerate(alpha_values):
        for ei, eps in enumerate(eps_values):
            theta_window, r_window, r2_window = run_single(eps, alpha, mode)
            result = classify_state(theta_window, r_window, r2_window)
            codes[ai, ei] = state_code(result)
            details[(ei, ai)] = result
        print(f"  [{mode}] alpha={alpha:.3f} done ({ai+1}/{len(alpha_values)}), "
              f"elapsed {time.time()-t_start:.0f}s")

    # ── colored state map ────────────────────────────────────────────────
    # pink/orange-led qualitative palette (no brown); cycles if there are
    # more distinct states than colors below.
    PALETTE_HEX = [
        "#ff6f91", "#ff9671", "#ffc75f", "#f94144", "#f8961e",
        "#f9844a", "#ff4d6d", "#ffb4a2", "#fcbf49", "#f77f00",
        "#d62828", "#ff85a1", "#ffa6c1", "#c9184a", "#e85d75",
        "#6a4c93", "#1982c4", "#8ac926",
    ]
    cmap_colors = [mcolors.to_rgb(PALETTE_HEX[i % len(PALETTE_HEX)]) for i in range(
        max(len(set(codes.flatten().tolist())), 2))]
    unique_codes = sorted(set(codes.flatten().tolist()), key=lambda c: (c[0] if c[0] != "incoherent" else -1,))
    code_to_color = {c: (0.9, 0.9, 0.9) if c[0] == "incoherent" else cmap_colors[i]
                      for i, c in enumerate(unique_codes)}

    rgb_grid = np.zeros((len(alpha_values), len(eps_values), 3))
    for ai in range(len(alpha_values)):
        for ei in range(len(eps_values)):
            rgb_grid[ai, ei] = code_to_color[codes[ai, ei]][:3]

    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.imshow(rgb_grid, origin="lower", aspect="auto",
              extent=[eps_values[0], eps_values[-1], alpha_values[0], alpha_values[-1]])
    ax.set_xlabel(r"Learning rate $\varepsilon$")
    ax.set_ylabel(r"Learning enhancement $\alpha$")
    ax.set_title(f"{MODEL_LABELS[mode]}: state classification\n"
                 f"(color = cluster count / mode m / static-drifting)", fontsize=11, fontweight="bold")

    legend_handles = []
    for c in unique_codes:
        if c[0] == "incoherent":
            lbl = "incoherent / unclassified"
        else:
            clusters, m, typ = c
            lbl = f"{clusters}-cluster, m={m}, {typ}"
        legend_handles.append(plt.Rectangle((0, 0), 1, 1, color=code_to_color[c], label=lbl))
    ax.legend(handles=legend_handles, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    plt.tight_layout()
    fname = f"ring_state_map_{mode}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fname}")

    # ── phase-offset profile panels at PROFILE_POINTS ──────────────────
    n_pts = len(PROFILE_POINTS)
    fig2, axes2 = plt.subplots(1, n_pts, figsize=(3.2 * n_pts, 3.2), squeeze=False)
    for col, (eps, alpha) in enumerate(PROFILE_POINTS):
        ei = int(np.argmin(np.abs(eps_values - eps)))
        ai = int(np.argmin(np.abs(alpha_values - alpha)))
        result = details[(ei, ai)]
        ax = axes2[0, col]
        ax.plot(np.arange(1, N + 1), result["abs_offset"], ".", ms=3, color="#2a78d6")
        ax.set_ylim(0, np.pi)
        ax.set_yticks([0, np.pi / 2, np.pi])
        ax.set_yticklabels(["0", r"$\pi/2$", r"$\pi$"])
        ax.set_title(fr"$\varepsilon$={eps_values[ei]:.3f}, $\alpha$={alpha_values[ai]:.2f}"
                     f"\n{result['clusters']}cl, m={result['m_est']}, {result['state_type']}", fontsize=8)
        ax.set_xlabel("oscillator index", fontsize=8)
        if col == 0:
            ax.set_ylabel(r"$|\Delta\varphi_{1,i}|$", fontsize=9)
    fig2.suptitle(f"{MODEL_LABELS[mode]}: phase-offset profiles at representative points", fontsize=11)
    plt.tight_layout()
    fname2 = f"ring_state_profiles_{mode}.png"
    plt.savefig(fname2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved {fname2}")

    np.savez(f"ring_state_classification_{mode}.npz", codes=codes,
             eps_values=eps_values, alpha_values=alpha_values)
    return codes, details


if __name__ == "__main__":
    all_codes = {}
    for mode in MODELS_TO_RUN:
        all_codes[mode] = run_model(mode)
    print("\nDone. One ring_state_map_<model>.png (colored classification grid) and "
          "one ring_state_profiles_<model>.png (phase-offset profile panels) per model.")