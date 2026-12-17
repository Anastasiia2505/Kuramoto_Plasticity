import numpy as np
import matplotlib.pyplot as plt
import time

# ── Companion to ring_figure1_replication.py (Figure 1 / Scenario I) ────
# Same idea as ring_figure7_profile_points.py: profile panels (raw phase
# AND the paper's |Delta phi_1,i| offset) for chosen (T, eps_s) points,
# plus a multistability probe across seeds. Uses the SAME engine and
# protocol as ring_figure1_replication.py (K dynamic via Eq. 4, v static
# via T directly through Eq. 3; 19000 interacting steps, last-100-step
# classification window, per the paper's stated methodology).

N = 100
L = 1.0
OMEGA_MEAN = 1.0
OMEGA_STD = 0.1
DT = 0.01
T_steps = 19000
window_steps = 100
settle = T_steps - window_steps
window_stride = 1

ALPHA_S = 1.0
M_CANDIDATES = [0, 0.5, 1, 1.5, 2]
ERRATIC_THRESHOLD = 0.3
SEED = 42

# ── EDIT THESE ────────────────────────────────────────────────────────────
# Profile panels: one simulation per entry. Pick points that should land on
# the paper's labeled states (b)-(h) in Figure 1 to check against their
# panels directly, e.g. state{0,s}, {0,d}, {0.5,d}, {1,d}, {1.5,d}, {1,s},
# {2,s} -- exact (T, eps_s) coordinates aren't given numerically in the
# paper, only their rough position on panel (a), so these are estimates.
POINTS_TO_ANALYZE = [
    {"T": 1.0, "eps_s": 0.02},   # should land near {0,s}
    {"T": 1.0, "eps_s": 0.08},   # should land near {0,d}
    {"T": 4.0, "eps_s": 0.08},   # should land near {0.5,d} or {1,d}
    {"T": 7.0, "eps_s": 0.08},   # should land near {1.5,d}
    {"T": 7.0, "eps_s": 0.02},   # should land near {1,s}
    {"T": 10.0, "eps_s": 0.00},             # default seed -> {1,s} (majority branch)
    {"T": 10.0, "eps_s": 0.00, "seed": 7},  # seed=7 -> {2,s}, confirmed two-peak
]
PROFILE_OUTPUT = "ring_figure1_profiles.png"
POINTS_PER_ROW = 3

# Multistability probe
PROBE_POINTS = [
    {"T": 4.0, "eps_s": 0.08},
    {"T": 7.0, "eps_s": 0.08},
]
N_SEEDS_PROBE = 5

# ── Ring geometry (shared) ────────────────────────────────────────────────
idx = np.arange(N)
raw_dist = np.abs(idx[:, None] - idx[None, :]).astype(float)
raw_dist = np.minimum(raw_dist, N - raw_dist)
col_idx = np.arange(N)[None, :]


def delay_steps_from_T(T_val):
    tau = (T_val / N) * raw_dist
    steps = np.round(tau / DT).astype(int)
    np.fill_diagonal(steps, 0)
    return steps, steps.max()


def run_single(T_val, eps_s, seed=SEED):
    delay_steps, max_steps = delay_steps_from_T(T_val)
    buffer_len = max_steps + 1

    rng = np.random.default_rng(seed)
    omega = rng.normal(OMEGA_MEAN, OMEGA_STD, N)
    theta = rng.uniform(0, 2 * np.pi, N)

    K = np.full((N, N), ALPHA_S)
    np.fill_diagonal(K, 0)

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

        dK = eps_s * (ALPHA_S * np.cos(diff) - K)
        np.fill_diagonal(dK, 0)

        buffer[slot] = theta.copy()
        theta = theta + DT * dtheta
        K = K + DT * dK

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


def offset_profile(theta_window):
    rel = theta_window - theta_window[:, [0]]
    rel = np.angle(np.exp(1j * rel))
    mean_rel = np.angle(np.mean(np.exp(1j * rel), axis=0))
    return np.abs(mean_rel)


def raw_phase_profile(theta_window):
    z = np.mean(np.exp(1j * theta_window), axis=0)
    return np.angle(z) % (2 * np.pi)


def make_profile_panels():
    results = []
    t0 = time.time()
    for p in POINTS_TO_ANALYZE:
        T_val, eps_s = p["T"], p["eps_s"]
        seed = p.get("seed", SEED)  # override per point to land on a specific
                                     # multistable branch, e.g. seed=7 at
                                     # (T=10, eps_s=0) gives {2,s} instead of
                                     # the default seed's {1,s}
        tw = run_single(T_val, eps_s, seed=seed)
        key, val = classify_state(tw)
        results.append((T_val, eps_s, seed, key, val, offset_profile(tw), raw_phase_profile(tw)))
        print(f"T={T_val:.2f} eps_s={eps_s:.4f} seed={seed} -> {key} (coh={val:.3f})  "
              f"[{time.time()-t0:.0f}s elapsed]")

    n = len(results)
    n_cols = min(POINTS_PER_ROW, n)
    n_rows = int(np.ceil(n / n_cols)) * 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.8 * n_rows), squeeze=False)

    for i, (T_val, eps_s, seed, key, val, off, raw) in enumerate(results):
        col = i % n_cols
        row_pair = (i // n_cols) * 2
        seed_note = f", seed={seed}" if seed != SEED else ""
        label = f"T={T_val:.1f}, $\\varepsilon_s$={eps_s:.3f}{seed_note}\n{key}, coh={val:.2f}"

        ax_off = axes[row_pair, col]
        ax_off.plot(np.arange(1, N + 1), off, ".", ms=3, color="#2a78d6")
        ax_off.set_ylim(0, np.pi)
        ax_off.set_yticks([0, np.pi / 2, np.pi])
        ax_off.set_yticklabels(["0", r"$\pi/2$", r"$\pi$"])
        ax_off.set_title(label, fontsize=8)
        if col == 0:
            ax_off.set_ylabel(r"$|\Delta\varphi_{1,i}|$", fontsize=9)

        ax_raw = axes[row_pair + 1, col]
        ax_raw.plot(np.arange(1, N + 1), raw, ".", ms=3, color="#d6622a")
        ax_raw.set_ylim(0, 2 * np.pi)
        ax_raw.set_yticks([0, np.pi, 2 * np.pi])
        ax_raw.set_yticklabels(["0", r"$\pi$", r"$2\pi$"])
        ax_raw.set_xlabel("oscillator index", fontsize=8)
        if col == 0:
            ax_raw.set_ylabel(r"$\varphi_i$ (raw phase)", fontsize=9)

    for j in range(n, n_rows // 2 * n_cols):
        axes[(j // n_cols) * 2, j % n_cols].axis("off")
        axes[(j // n_cols) * 2 + 1, j % n_cols].axis("off")

    plt.tight_layout()
    plt.savefig(PROFILE_OUTPUT, dpi=150, bbox_inches="tight")
    print(f"\nSaved {PROFILE_OUTPUT}")


def probe_multistability():
    print("\n--- Multistability probe ---")
    for p in PROBE_POINTS:
        T_val, eps_s = p["T"], p["eps_s"]
        found = []
        for s in range(N_SEEDS_PROBE):
            seed = 1000 + s
            tw = run_single(T_val, eps_s, seed=seed)
            key, val = classify_state(tw)
            found.append((seed, key, val))
            print(f"  T={T_val:.2f} eps_s={eps_s:.4f} seed={seed} -> {key} (coh={val:.3f})")
        unique_states = {k for _, k, _ in found}
        if len(unique_states) > 1:
            print(f"  => MULTISTABLE at (T={T_val}, eps_s={eps_s}): "
                  f"{len(unique_states)} distinct states across {N_SEEDS_PROBE} seeds: {unique_states}")
        else:
            print(f"  => consistent state across all {N_SEEDS_PROBE} seeds: {unique_states}")


if __name__ == "__main__":
    make_profile_panels()
    probe_multistability()