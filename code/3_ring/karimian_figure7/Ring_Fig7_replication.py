import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import time

# ── Faithful replication of Figure 7 from Karimian et al. 2019 ─────────────
# "Effects of Synaptic and Myelin Plasticity on Learning in a Network of
#  Kuramoto Phase Oscillators" (arXiv 1902.06272 / Chaos 29, 083122)
#
# Scenario III: BOTH coupling strength K and conduction velocity v are
# dynamic. K's own learning rate/enhancement (eps_s, alpha_s) are held
# FIXED at the paper's "fast learning" values (Table II), while the state
# of the network is mapped over the velocity-plasticity parameters
# (alpha_v, eps_v), using the paper's own pairwise-Hebbian velocity rule
# (Eq. 5) -- i.e. this is your "pairwise" v-plasticity model specifically,
# run with K also learning (not static).
#
# This script uses the PAPER'S OWN normalization (Eqs 1-5, Table I/II),
# not the ring_state_classification_sweep.py convention -- the two use
# different distance/velocity scales and are not directly comparable
# point-for-point without converting units. See the note at the bottom.

# ── Table I: network parameters ─────────────────────────────────────────
N = 10
L = 1.0
OMEGA_MEAN = 1.0          # paper: omega_i ~ N(1, 0.01). The mean MATTERS
                          # here even though this is a Kuramoto model --
                          # with transmission delays, sin(phi_j(t-tau)-phi_i(t))
                          # picks up an extra Omega*tau_ij phase offset once
                          # you substitute phi = Omega*t + psi. That term is
                          # exactly what generates nonzero coherent-wave modes
                          # (m=1, 1.5, 2, ...); dropping Omega to 0 removes it
                          # and collapses everything to trivial m=0 states.
OMEGA_STD = 0.1           # sigma=0.1, i.e. variance 0.01 as stated
DT = 0.01
T_steps = 30000           # 300 time units
settle = 20000             # discard first 200 time units (transients)
window_steps = 5000        # average over the last 50 time units
window_stride = 10         # subsample the window every N steps (speed)

# ── Table II, Scenario III: dynamic K and v ─────────────────────────────
EPS_S = 0.1
ALPHA_S = 1.0
V_INIT = 0.14             # => T ~= 7 initially, per the paper's own text
V_MIN = 0.1               # paper: "bounded from below at 0.1"
V_MAX = 1e4               # no stated upper bound; generous numerical safety cap

# ── Sweep grid: (alpha_v, eps_v), matching Figure 7's axes ──────────────
ALPHA_V_VALUES = np.linspace(0, 10, 11)      # x-axis, 0 to 10
EPS_V_VALUES = np.linspace(0, 0.10, 11)      # y-axis, 0 to 0.10

# Candidate coherent-wave modes the paper searches over (Eq. 6/7 text)
M_CANDIDATES = [0, 0.5, 1, 1.5, 2]
ERRATIC_THRESHOLD = 0.3   # best r1/r2 below this => "erratic" (gray), per
                          # the paper's description of Fig. 7's gray circles

OUTPUT_FILENAME = "ring_figure7_state_map_100N_1.png"
SEED = 42

# ── Ring geometry, paper's own normalization (Eqs 2-3) ──────────────────
idx = np.arange(N)
raw_dist = np.abs(idx[:, None] - idx[None, :]).astype(float)
raw_dist = np.minimum(raw_dist, N - raw_dist)
d_ij = (L / N) * raw_dist                       # Eq. 2
d_ij_safe = d_ij.copy()
np.fill_diagonal(d_ij_safe, 1.0)                # avoid /0 on the diagonal
col_idx = np.arange(N)[None, :]

buffer_len = int(np.ceil((d_ij.max() / V_MIN) / DT)) + 1


def delay_steps_from_v(v_matrix):
    tau = d_ij_safe / v_matrix                  # tau_ij = d_ij / v_ij
    steps = np.round(tau / DT).astype(int)
    steps = np.clip(steps, 0, buffer_len - 1)
    np.fill_diagonal(steps, 0)
    return steps


def run_single(alpha_v, eps_v, seed=SEED):
    rng = np.random.default_rng(seed)
    omega = rng.normal(OMEGA_MEAN, OMEGA_STD, N)
    theta = rng.uniform(0, 2 * np.pi, N)

    K = np.full((N, N), ALPHA_S)                # start fixed at max value
    np.fill_diagonal(K, 0)

    v = np.full((N, N), V_INIT)
    np.fill_diagonal(v, 1.0)                     # placeholder, unused (diag skipped)
    delay_steps = delay_steps_from_v(v)

    buffer = np.zeros((buffer_len, N))
    for k in range(buffer_len):
        buffer[k] = theta + omega * (k - buffer_len) * DT

    theta_window = []
    w = 0

    for t in range(T_steps):
        slot = t % buffer_len
        row_idx = (slot - delay_steps) % buffer_len
        theta_delayed = buffer[row_idx, col_idx]

        diff = theta[:, None] - theta_delayed    # phi_i(t) - phi_j(t-tau_ij)
        coupling = (K / N) * np.sin(-diff)
        dtheta = omega + coupling.sum(axis=1)

        dK = EPS_S * (ALPHA_S * np.cos(diff) - K)          # Eq. 4
        np.fill_diagonal(dK, 0)

        dv = eps_v * (alpha_v * np.cos(diff) - v)           # Eq. 5
        np.fill_diagonal(dv, 0)

        buffer[slot] = theta.copy()
        theta = theta + DT * dtheta
        K = K + DT * dK
        v = np.clip(v + DT * dv, V_MIN, V_MAX)
        np.fill_diagonal(v, 1.0)
        delay_steps = delay_steps_from_v(v)

        if t >= settle and (t - settle) % window_stride == 0:
            theta_window.append(theta.copy())
            w += 1
            if t >= T_steps - 1:
                pass

    return np.array(theta_window)


def classify_state(theta_window):
    """Paper's Eqs. 6-8 classification: search candidate modes m, compute
    time-averaged r1 (single-cluster) and r2 (double-cluster) coherence
    for each, and keep whichever (type, m) combination maximizes coherence.
    Eq. 6 is e^{i[phi_j(t) +/- 2*pi*m*(j-1)/N]} -- a traveling wave can wind
    either direction around the ring depending on how symmetry happened to
    break, so both signs must be tested (m=0 has only one sign, they're
    identical). Returns ('erratic',) or (m, 's'|'d')."""
    j_minus_1 = np.arange(N)  # (j-1) with j=1..N -> 0..N-1, matches paper's 1-indexing offset

    best_val = -1.0
    best_key = None

    for m in M_CANDIDATES:
        signs = [1.0] if m == 0 else [1.0, -1.0]
        for sign in signs:
            phase_shift = sign * 2 * np.pi * m * j_minus_1 / N
            # r1: single-cluster order parameter (Eq. 6), averaged over window
            z1 = np.mean(np.exp(1j * (theta_window + phase_shift[None, :])), axis=1)
            r1_t = np.abs(z1)
            r1_mean = r1_t.mean()

            # r2: double-cluster order parameter (Eq. 7-8)
            zprime = np.mean(np.exp(2j * (theta_window + phase_shift[None, :])), axis=1)
            r2_t = np.abs(zprime - z1 ** 2)
            r2_mean = r2_t.mean()

            if r1_mean > best_val:
                best_val, best_key = r1_mean, (m, "s")
            if r2_mean > best_val:
                best_val, best_key = r2_mean, (m, "d")

    if best_val < ERRATIC_THRESHOLD:
        return ("erratic",), best_val
    return best_key, best_val


def run_grid():
    n_a, n_e = len(ALPHA_V_VALUES), len(EPS_V_VALUES)
    codes = np.empty((n_e, n_a), dtype=object)
    coherence = np.zeros((n_e, n_a))

    t_start = time.time()
    total = n_a * n_e
    count = 0
    for ei, eps_v in enumerate(EPS_V_VALUES):
        for ai, alpha_v in enumerate(ALPHA_V_VALUES):
            theta_window = run_single(alpha_v, eps_v)
            key, val = classify_state(theta_window)
            codes[ei, ai] = key
            coherence[ei, ai] = val
            count += 1
            elapsed = time.time() - t_start
            print(f"[{count}/{total}] alpha_v={alpha_v:.2f} eps_v={eps_v:.4f} "
                  f"-> {key} (coh={val:.3f})  [{elapsed:.0f}s elapsed]")

    return codes, coherence


# ── Plot: color-coded state map, same spirit as the paper's Figure 1/7a ──
PALETTE_HEX = [
    "#ff6f91", "#ff9671", "#ffc75f", "#f94144", "#f8961e",
    "#f9844a", "#ff4d6d", "#ffb4a2", "#fcbf49", "#f77f00",
    "#d62828", "#ff85a1", "#ffa6c1", "#c9184a", "#e85d75",
]
ERRATIC_COLOR = "#999999"


def plot_state_map(codes):
    unique_keys = sorted({k for row in codes for k in row if k != ("erratic",)},
                          key=lambda k: (k[1], k[0]))
    key_to_color = {}
    for i, k in enumerate(unique_keys):
        key_to_color[k] = PALETTE_HEX[i % len(PALETTE_HEX)]
    key_to_color[("erratic",)] = ERRATIC_COLOR

    n_e, n_a = codes.shape
    rgb = np.zeros((n_e, n_a, 3))
    for ei in range(n_e):
        for ai in range(n_a):
            rgb[ei, ai] = mcolors.to_rgb(key_to_color[codes[ei, ai]])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(rgb, origin="lower", aspect="auto",
              extent=[ALPHA_V_VALUES[0], ALPHA_V_VALUES[-1],
                      EPS_V_VALUES[0], EPS_V_VALUES[-1]])
    ax.set_xlabel(r"$\alpha_v$ (velocity enhancement factor)")
    ax.set_ylabel(r"$\varepsilon_v$ (velocity learning rate)")
    ax.set_title("Figure 7 replication: Scenario III state map\n"
                  r"($\varepsilon_s$=0.1, $\alpha_s$=1 fixed; pairwise-Hebbian $v$)")

    handles = [plt.Line2D([0], [0], marker="s", color="w",
                           markerfacecolor=key_to_color[k], markersize=10,
                           label=(f"state {{{k[0]},{k[1]}}}" if k != ("erratic",) else "erratic"))
               for k in unique_keys + [("erratic",)]]
    ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc="upper left",
              fontsize=8, title="state {m, cluster}")

    plt.tight_layout()
    plt.savefig(OUTPUT_FILENAME, dpi=150, bbox_inches="tight")
    print(f"\nSaved {OUTPUT_FILENAME}")


if __name__ == "__main__":
    codes, coherence = run_grid()
    plot_state_map(codes)
    np.savez("ring_figure7_data_10N_1.npz", codes=codes, coherence=coherence,
             alpha_v_values=ALPHA_V_VALUES, eps_v_values=EPS_V_VALUES)
    print("Saved ring_figure7_data_10N_1.npz")

# ── Note on comparing this to ring_state_classification_sweep.py ────────
# This script uses the PAPER's distance/velocity normalization
# (d_ij = (L/N)*min(|i-j|,N-|i-j|), so v has units of "ring fractions per
# time unit" and v=0.14 means T~=7). Your other sweep script
# (ring_state_classification_sweep.py / ring_profile_points.py) instead
# uses d_ij = min(|i-j|,N-|i-j|) directly (ring-index units, no /N), so a
# "v=30" there is NOT the same physical velocity as "v=30" here. If you
# want results from the two scripts on a shared axis, convert with
# v_index_units = N * v_paper_units (so v_paper=0.14 <-> v_index=14).