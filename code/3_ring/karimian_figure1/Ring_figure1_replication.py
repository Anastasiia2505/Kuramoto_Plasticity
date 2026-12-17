import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import time
import sys

# ── Replication of Figure 1 from Karimian et al. 2019 ───────────────────
# Scenario I: coupling strength K is DYNAMIC (Eq. 4), conduction velocity
# is STATIC -- no velocity plasticity at all (eps_v = alpha_v = 0). Delay
# is set directly by the parameter T via Eq. 3: tau_ij = (T/N)*d_ij_index,
# with alpha_s = 1 fixed throughout. Swept axes: T in [0,10], eps_s in
# [0,0.10] -- same ranges as Figure 7, same classify_state (Eqs. 6-8,
# +/- m aware) as ring_figure7_multimodel.py. This is a good sanity check
# precisely because it's the SIMPLEST scenario: no v dynamics racing
# against K, no extra free parameters like V_MAX to guess.

N = 100
L = 1.0
OMEGA_MEAN = 1.0
OMEGA_STD = 0.1
DT = 0.01
# Paper: 20000 total steps, first 1000 non-interacting (just to pre-fill the
# delay buffer -- our buffer init already does this in closed form, so our
# T_steps below is the paper's "19000 steps of interest" directly).
# Classification/offset-averaging window: paper says "last 100 time STEPS"
# (not time units) -- at dt=0.01 that's 1 time unit, much shorter than what
# we used before.
T_steps = 19000
window_steps = 100
settle = T_steps - window_steps
window_stride = 1

ALPHA_S = 1.0   # fixed, per Table II Scenario I

T_VALUES = np.linspace(0, 10, 11)        # x-axis
EPS_S_VALUES = np.linspace(0, 0.10, 11)  # y-axis

M_CANDIDATES = [0, 0.5, 1, 1.5, 2]
ERRATIC_THRESHOLD = 0.3
SEED = 42
OUTPUT_FILENAME = "ring_figure1_state_map.png"
DATA_FILENAME = "ring_figure1_data.npz"

idx = np.arange(N)
raw_dist = np.abs(idx[:, None] - idx[None, :]).astype(float)
raw_dist = np.minimum(raw_dist, N - raw_dist)   # Eq. 2's min(|i-j|,N-|i-j|) part
col_idx = np.arange(N)[None, :]


def delay_steps_from_T(T_val):
    # tau_ij = (T/N) * min(|i-j|, N-|i-j|)   -- Eq. 3, with L folded into T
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


def self_check():
    ok = True
    # At T=0 (zero delay), eps_s=0 (K frozen at alpha_s=1 >> Kc), this is
    # plain all-to-all Kuramoto with strong uniform coupling -- it MUST
    # synchronize to a single global cluster, state {0,s}, with near-1
    # coherence. If this fails, something is fundamentally broken.
    tw = run_single(0.0, 0.0, seed=7)
    key, val = classify_state(tw)
    if key != (0, "s") or val < 0.9:
        print(f"SELF-CHECK FAILED: T=0, eps_s=0 should trivially give "
              f"{{0,s}} with coh>0.9 (plain strongly-coupled Kuramoto, "
              f"alpha_s=1 >> Kc={np.sqrt(8/np.pi)*OMEGA_STD:.3f}). "
              f"Got {key} (coh={val:.3f}).")
        ok = False

    # Synthetic +/- m traveling wave sign check (same as figure7 scripts)
    N_test = 40
    for m_true, sign_true in [(1, 1.0), (1.5, -1.0)]:
        t_axis = np.arange(500)
        synth = (sign_true * 2 * np.pi * m_true * np.arange(N_test) / N_test)[None, :] \
            + 0.01 * np.random.default_rng(0).normal(size=(len(t_axis), N_test))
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
                  f"traveling wave detected as {best_key} (coh={best_val:.2f}).")
            ok = False

    if ok:
        print("Self-check passed: T=0/eps_s=0 trivial case OK, +/- m detection OK.")
    else:
        print("Self-check FAILED -- fix before trusting the sweep below.")
        sys.exit(1)
    return ok


def run_grid():
    n_T, n_e = len(T_VALUES), len(EPS_S_VALUES)
    codes = np.empty((n_e, n_T), dtype=object)
    coherence = np.zeros((n_e, n_T))

    t_start = time.time()
    total = n_T * n_e
    count = 0
    for ei, eps_s in enumerate(EPS_S_VALUES):
        for Ti, T_val in enumerate(T_VALUES):
            theta_window = run_single(T_val, eps_s)
            key, val = classify_state(theta_window)
            codes[ei, Ti] = key
            coherence[ei, Ti] = val
            count += 1
            elapsed = time.time() - t_start
            print(f"[{count}/{total}] T={T_val:.2f} eps_s={eps_s:.4f} "
                  f"-> {key} (coh={val:.3f})  [{elapsed:.0f}s elapsed]")

    return codes, coherence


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

    n_e, n_T = codes.shape
    rgb = np.zeros((n_e, n_T, 3))
    for ei in range(n_e):
        for Ti in range(n_T):
            rgb[ei, Ti] = mcolors.to_rgb(key_to_color[codes[ei, Ti]])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(rgb, origin="lower", aspect="auto",
              extent=[T_VALUES[0], T_VALUES[-1], EPS_S_VALUES[0], EPS_S_VALUES[-1]])
    ax.set_xlabel(r"$T$ (delay parameter, $T=L/v$)")
    ax.set_ylabel(r"$\varepsilon_s$ (coupling learning rate)")
    ax.set_title("Figure 1 replication: Scenario I state map\n"
                  r"($\alpha_s$=1 fixed; K dynamic, $v$ static)")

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
    print(f"N = {N}, grid = {len(T_VALUES)} x {len(EPS_S_VALUES)}, seed = {SEED}, "
          f"T_steps = {T_steps}, settle = {settle}")
    self_check()
    codes, coherence = run_grid()
    plot_state_map(codes)
    np.savez(DATA_FILENAME, codes=codes, coherence=coherence,
             T_values=T_VALUES, eps_s_values=EPS_S_VALUES)
    print(f"Saved {DATA_FILENAME}")