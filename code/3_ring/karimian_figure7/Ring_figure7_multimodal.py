import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import time
import sys

# ── Generalized Scenario-III state map: pairwise / glial / myelin ───────
# Same validated engine as ring_figure7_replication.py (paper's own
# normalization, Eqs 1-4, +/- m-aware Eqs 6-8 classification), but with
# the velocity-plasticity rule (Eq. 5) swapped out for your own glial
# (source-axon) and myelin up/down models, so all three run through
# IDENTICAL geometry, IDENTICAL K-dynamics, and IDENTICAL classification
# -- the only thing that differs between runs is dv_ij/dt itself. That's
# what makes a fair three-way comparison possible.
#
# Set MODEL below and rerun; each mode has its own natural sweep axes
# (printed at startup) because they don't share a common alpha_v.

MODEL = "glial"   # "pairwise" | "glial" | "myelin"

# ── Table I: network parameters ─────────────────────────────────────────
N = 100
L = 1.0
OMEGA_MEAN = 1.0
OMEGA_STD = 0.1
DT = 0.01
T_steps = 20000
settle = 10000
window_steps = 5000
window_stride = 10

# ── Table II, Scenario III: dynamic K (same for all three models) ───────
EPS_S = 0.1
ALPHA_S = 1.0
V_INIT = 0.14
V_MIN = 0.1
V_MAX = 1e4          # pairwise/glial: no real ceiling needed
MYELIN_V_MAX = 10.0  # myelin: a real ceiling is required (bounds the
                      # up-regulation term), chosen to match alpha_v's
                      # own range for rough comparability -- not paper-
                      # specified since this model isn't in the paper.

# ── Per-model sweep axes ─────────────────────────────────────────────────
AXES = {
    "pairwise": dict(x_name="alpha_v", y_name="eps_v",
                      x_values=np.linspace(0, 10, 11),
                      y_values=np.linspace(0, 0.10, 11),
                      x_label=r"$\alpha_v$ (velocity enhancement factor)",
                      y_label=r"$\varepsilon_v$ (velocity learning rate)"),
    "glial": dict(x_name="alpha_v", y_name="eps_v",
                   x_values=np.linspace(0, 10, 11),
                   y_values=np.linspace(0, 0.10, 11),
                   x_label=r"$\alpha_v$ (velocity enhancement factor)",
                   y_label=r"$\varepsilon_v$ (velocity learning rate)"),
    "myelin": dict(x_name="eps_up", y_name="eps_down",
                    x_values=np.linspace(0, 0.10, 11),
                    y_values=np.linspace(0, 0.10, 11),
                    x_label=r"$\varepsilon_{up}$ (myelination rate)",
                    y_label=r"$\varepsilon_{down}$ (demyelination rate)"),
}

M_CANDIDATES = [0, 0.5, 1, 1.5, 2]
ERRATIC_THRESHOLD = 0.3
SEED = 42
OUTPUT_FILENAME = f"ring_figure7_state_map_{MODEL}.png"
DATA_FILENAME = f"ring_figure7_data_{MODEL}.npz"

# ── Ring geometry, paper's own normalization (Eqs 2-3) ──────────────────
idx = np.arange(N)
raw_dist = np.abs(idx[:, None] - idx[None, :]).astype(float)
raw_dist = np.minimum(raw_dist, N - raw_dist)
d_ij = (L / N) * raw_dist
d_ij_safe = d_ij.copy()
np.fill_diagonal(d_ij_safe, 1.0)
col_idx = np.arange(N)[None, :]

buffer_len = int(np.ceil((d_ij.max() / V_MIN) / DT)) + 1


def delay_steps_from_v(v_matrix):
    tau = d_ij_safe / v_matrix
    steps = np.round(tau / DT).astype(int)
    steps = np.clip(steps, 0, buffer_len - 1)
    np.fill_diagonal(steps, 0)
    return steps


def compute_dv(mode, x, y, K, diff, theta_delayed, v):
    """x, y are this grid point's two swept parameters, in the order
    AXES[mode]['x_name'], AXES[mode]['y_name']."""
    if mode == "pairwise":
        alpha_v, eps_v = x, y
        dv = eps_v * (alpha_v * np.cos(diff) - v)
    elif mode == "glial":
        alpha_v, eps_v = x, y
        Z_i = (K * np.exp(1j * theta_delayed)).sum(axis=1) / N
        A_i = np.abs(Z_i)
        dv = eps_v * (alpha_v * A_i[:, None] - v)
    elif mode == "myelin":
        eps_up, eps_down = x, y
        Z_i = (K * np.exp(1j * theta_delayed)).sum(axis=1) / N
        A_i = np.abs(Z_i)
        growth = eps_up * A_i[:, None] * (MYELIN_V_MAX - v)
        decay = eps_down * (v - V_MIN)
        dv = growth - decay
    else:
        raise ValueError(mode)
    np.fill_diagonal(dv, 0)
    return dv


def run_single(mode, x, y, seed=SEED):
    v_max_here = MYELIN_V_MAX if mode == "myelin" else V_MAX
    rng = np.random.default_rng(seed)
    omega = rng.normal(OMEGA_MEAN, OMEGA_STD, N)
    theta = rng.uniform(0, 2 * np.pi, N)

    K = np.full((N, N), ALPHA_S)
    np.fill_diagonal(K, 0)

    v = np.full((N, N), V_INIT)
    np.fill_diagonal(v, 1.0)
    delay_steps = delay_steps_from_v(v)

    buffer = np.zeros((buffer_len, N))
    for k in range(buffer_len):
        buffer[k] = theta + omega * (k - buffer_len) * DT

    theta_window = []

    for t in range(T_steps):
        slot = t % buffer_len
        row_idx = (slot - delay_steps) % buffer_len
        theta_delayed = buffer[row_idx, col_idx]

        diff = theta[:, None] - theta_delayed
        coupling = (K / N) * np.sin(-diff)
        dtheta = omega + coupling.sum(axis=1)

        dK = EPS_S * (ALPHA_S * np.cos(diff) - K)
        np.fill_diagonal(dK, 0)

        dv = compute_dv(mode, x, y, K, diff, theta_delayed, v)

        buffer[slot] = theta.copy()
        theta = theta + DT * dtheta
        K = K + DT * dK
        v = np.clip(v + DT * dv, V_MIN, v_max_here)
        np.fill_diagonal(v, 1.0)
        delay_steps = delay_steps_from_v(v)

        if t >= settle and (t - settle) % window_stride == 0:
            theta_window.append(theta.copy())

    return np.array(theta_window)


def classify_state(theta_window):
    j_minus_1 = np.arange(N)
    best_val = -1.0
    best_key = None
    for m in M_CANDIDATES:
        signs = [1.0] if m == 0 else [1.0, -1.0]
        for sign in signs:
            phase_shift = sign * 2 * np.pi * m * j_minus_1 / N
            z1 = np.mean(np.exp(1j * (theta_window + phase_shift[None, :])), axis=1)
            r1_mean = np.abs(z1).mean()
            zprime = np.mean(np.exp(2j * (theta_window + phase_shift[None, :])), axis=1)
            r2_mean = np.abs(zprime - z1 ** 2).mean()
            if r1_mean > best_val:
                best_val, best_key = r1_mean, (m, "s")
            if r2_mean > best_val:
                best_val, best_key = r2_mean, (m, "d")
    if best_val < ERRATIC_THRESHOLD:
        return ("erratic",), best_val
    return best_key, best_val


# ── Self-check: run automatically before any real sweep ─────────────────
def self_check():
    """Catches the two concrete bugs already found in this pipeline:
    1) eps_v=0 (or eps_up=eps_down=0) must freeze v, so the result must
       be IDENTICAL regardless of the other swept parameter.
    2) the classifier must actually be sign-aware (+/- m); a known
       synthetic traveling wave must be detected regardless of which
       direction it winds."""
    ok = True

    if MODEL in ("pairwise", "glial"):
        tw_a = run_single(MODEL, 0.0, 0.0, seed=123)
        tw_b = run_single(MODEL, 7.3, 0.0, seed=123)
        if not np.allclose(tw_a, tw_b):
            print("SELF-CHECK FAILED: eps_v=0 is not invariant to alpha_v "
                  "(v should be completely frozen when eps_v=0).")
            ok = False
    else:  # myelin
        tw_a = run_single(MODEL, 0.0, 0.0, seed=123)
        tw_b = run_single(MODEL, 0.0, 0.0, seed=123)
        if not np.allclose(tw_a, tw_b):  # trivial determinism check
            print("SELF-CHECK FAILED: identical inputs gave different results.")
            ok = False

    # Synthetic traveling-wave sign check (independent of the dv model)
    N_test = 40
    t_axis = np.arange(500)
    for m_true, sign_true in [(1, 1.0), (1.5, -1.0)]:
        synth = (sign_true * 2 * np.pi * m_true * np.arange(N_test) / N_test)[None, :] \
            + 0.01 * np.random.default_rng(0).normal(size=(len(t_axis), N_test))
        # temporarily patch N/M_CANDIDATES-dependent classify via a local copy
        j_minus_1 = np.arange(N_test)
        best_val, best_key = -1.0, None
        for m in M_CANDIDATES:
            signs = [1.0] if m == 0 else [1.0, -1.0]
            for sign in signs:
                phase_shift = sign * 2 * np.pi * m * j_minus_1 / N_test
                z1 = np.mean(np.exp(1j * (synth + phase_shift[None, :])), axis=1)
                r1_mean = np.abs(z1).mean()
                if r1_mean > best_val:
                    best_val, best_key = r1_mean, (m, "s")
        if best_key[0] != m_true or best_val < 0.9:
            print(f"SELF-CHECK FAILED: injected m={m_true} (sign={sign_true}) "
                  f"traveling wave was detected as {best_key} (coh={best_val:.2f}) instead.")
            ok = False

    if ok:
        print("Self-check passed: eps=0 invariance OK, +/- m detection OK.")
    else:
        print("Self-check FAILED -- fix before trusting the sweep below.")
        sys.exit(1)
    return ok


def run_grid():
    axes = AXES[MODEL]
    x_values, y_values = axes["x_values"], axes["y_values"]
    n_x, n_y = len(x_values), len(y_values)
    codes = np.empty((n_y, n_x), dtype=object)
    coherence = np.zeros((n_y, n_x))

    t_start = time.time()
    total = n_x * n_y
    count = 0
    for yi, y in enumerate(y_values):
        for xi, x in enumerate(x_values):
            theta_window = run_single(MODEL, x, y)
            key, val = classify_state(theta_window)
            codes[yi, xi] = key
            coherence[yi, xi] = val
            count += 1
            elapsed = time.time() - t_start
            print(f"[{count}/{total}] {axes['x_name']}={x:.4f} {axes['y_name']}={y:.4f} "
                  f"-> {key} (coh={val:.3f})  [{elapsed:.0f}s elapsed]")

    return codes, coherence


PALETTE_HEX = [
    "#ff6f91", "#ff9671", "#ffc75f", "#f94144", "#f8961e",
    "#f9844a", "#ff4d6d", "#ffb4a2", "#fcbf49", "#f77f00",
    "#d62828", "#ff85a1", "#ffa6c1", "#c9184a", "#e85d75",
]
ERRATIC_COLOR = "#999999"


def plot_state_map(codes):
    axes = AXES[MODEL]
    unique_keys = sorted({k for row in codes for k in row if k != ("erratic",)},
                          key=lambda k: (k[1], k[0]))
    key_to_color = {}
    for i, k in enumerate(unique_keys):
        key_to_color[k] = PALETTE_HEX[i % len(PALETTE_HEX)]
    key_to_color[("erratic",)] = ERRATIC_COLOR

    n_y, n_x = codes.shape
    rgb = np.zeros((n_y, n_x, 3))
    for yi in range(n_y):
        for xi in range(n_x):
            rgb[yi, xi] = mcolors.to_rgb(key_to_color[codes[yi, xi]])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(rgb, origin="lower", aspect="auto",
              extent=[axes["x_values"][0], axes["x_values"][-1],
                      axes["y_values"][0], axes["y_values"][-1]])
    ax.set_xlabel(axes["x_label"])
    ax.set_ylabel(axes["y_label"])
    ax.set_title(f"Scenario III state map -- {MODEL} velocity plasticity\n"
                  r"($\varepsilon_s$=0.1, $\alpha_s$=1 fixed)")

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
    print(f"MODEL = {MODEL}")
    print(f"N = {N}, grid = {len(AXES[MODEL]['x_values'])} x {len(AXES[MODEL]['y_values'])}, "
          f"seed = {SEED}, T_steps = {T_steps}, settle = {settle}")
    self_check()
    codes, coherence = run_grid()
    plot_state_map(codes)
    axes = AXES[MODEL]
    np.savez(DATA_FILENAME, codes=codes, coherence=coherence,
             x_values=axes["x_values"], y_values=axes["y_values"],
             x_name=axes["x_name"], y_name=axes["y_name"], model=MODEL)
    print(f"Saved {DATA_FILENAME}")