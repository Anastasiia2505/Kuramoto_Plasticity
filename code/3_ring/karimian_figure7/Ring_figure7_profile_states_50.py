import numpy as np
import time
import json

# ── 50-trial ensemble voting, exactly per the paper's stated procedure ──
# "We perform 50 simulations with different randomizations of initial
#  conditions for each parameter combination... We select the most
#  frequently observed combination of coherent-wave mode of synchronization
#  and cluster-formation... as the characteristic final state. Whenever the
#  characteristic state is observed in less than 70% of the simulations, we
#  additionally identify a secondary state as the one occurring for at
#  least 50% of the remaining simulations (i.e., of those not classified as
#  the characteristic state). If no secondary state can be unambiguously
#  identified, we regard the state as uncharacterizable. This procedure
#  assumes that states are discernible for individual simulations... If
#  this assumption is violated, we regard the system as erratic."
#
# Two judgment calls the paper's text doesn't pin down numerically, flagged
# here explicitly rather than hidden:
#   1) "simulations" in the 70%/50% fractions is taken as ALL n_trials
#      (not just the characterizable subset).
#   2) The "individual simulations aren't discernible" -> whole-point
#      "erratic" criterion needs a threshold; we use: if MORE THAN HALF of
#      the n_trials are individually erratic (their own classify_state
#      coherence below ERRATIC_THRESHOLD), the whole point is "erratic".
#
# Engine is identical to ring_figure7_multimodel.py (paper's normalization,
# Eqs 1-5, +/- m-aware Eqs 6-8 classification), reused here unchanged.

N = 100
L = 1.0
OMEGA_MEAN = 1.0
OMEGA_STD = 0.1
DT = 0.01
T_steps = 19000
window_steps = 100
settle = T_steps - window_steps
window_stride = 1

EPS_S = 0.1
ALPHA_S = 1.0
V_INIT = 0.14
V_MIN = 0.1
V_MAX = 1e4
MYELIN_V_MAX = 10.0

M_CANDIDATES = [0, 0.5, 1, 1.5, 2]
ERRATIC_THRESHOLD = 0.3
N_TRIALS = 50
BASE_SEED = 2000  # trial k uses seed BASE_SEED + k

MODE = "pairwise"
POINTS = [
    {"x": 0.0, "y": 0.02},
    {"x": 2.0, "y": 0.02},
    {"x": 5.0, "y": 0.02},
    {"x": 2.0, "y": 0.10},
    {"x": 5.0, "y": 0.10},
    {"x": 10.0, "y": 0.10},   # the alpha_v=10, eps_v=0.10 corner we probed earlier
]
OUTPUT_JSON = "ring_figure7_ensemble_profile_results.json"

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


def run_single(mode, x, y, seed):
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
    best_val, best_key = -1.0, None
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


def key_str(k):
    return "erratic" if k == ("erratic",) else f"{k[0]},{k[1]}"


def ensemble_classify(mode, x, y, n_trials=N_TRIALS, verbose=True):
    labels = []
    t0 = time.time()
    for i in range(n_trials):
        seed = BASE_SEED + i
        tw = run_single(mode, x, y, seed)
        key, val = classify_state(tw)
        labels.append(key)
        if verbose:
            print(f"    trial {i+1}/{n_trials} seed={seed} -> {key_str(key)} "
                  f"(coh={val:.3f})  [{time.time()-t0:.0f}s elapsed]")

    n_erratic = sum(1 for k in labels if k == ("erratic",))
    erratic_frac = n_erratic / n_trials

    if erratic_frac > 0.5:
        return dict(result="erratic", characteristic=None, char_frac=None,
                    secondary=None, secondary_frac=None,
                    erratic_frac=erratic_frac, n_trials=n_trials,
                    note="majority of individual trials uncharacterizable")

    from collections import Counter
    non_erratic = [k for k in labels if k != ("erratic",)]
    counts = Counter(non_erratic)
    characteristic, char_count = counts.most_common(1)[0]
    char_frac = char_count / n_trials

    if char_frac >= 0.70:
        return dict(result="characterized", characteristic=key_str(characteristic),
                    char_frac=char_frac, secondary=None, secondary_frac=None,
                    erratic_frac=erratic_frac, n_trials=n_trials, note=None)

    remainder = [k for k in labels if k != characteristic]
    remainder_count = len(remainder)
    remainder_counts = Counter(remainder)
    if remainder_counts:
        secondary, sec_count = remainder_counts.most_common(1)[0]
        sec_frac_of_remainder = sec_count / remainder_count if remainder_count else 0
        if sec_frac_of_remainder >= 0.50 and secondary != ("erratic",):
            return dict(result="characterized_with_secondary",
                        characteristic=key_str(characteristic), char_frac=char_frac,
                        secondary=key_str(secondary),
                        secondary_frac=sec_count / n_trials,
                        erratic_frac=erratic_frac, n_trials=n_trials, note=None)

    return dict(result="uncharacterizable", characteristic=key_str(characteristic),
                char_frac=char_frac, secondary=None, secondary_frac=None,
                erratic_frac=erratic_frac, n_trials=n_trials,
                note="no secondary reached 50% of the remainder")


if __name__ == "__main__":
    print(f"MODE={MODE}, N={N}, N_TRIALS={N_TRIALS}, T_steps={T_steps}, "
          f"{len(POINTS)} points")
    all_results = []
    t0 = time.time()
    for p in POINTS:
        x, y = p["x"], p["y"]
        print(f"\n=== point x={x}, y={y} ===")
        res = ensemble_classify(MODE, x, y)
        res.update(x=x, y=y)
        all_results.append(res)
        print(f"  -> {res}")
        print(f"  [{time.time()-t0:.0f}s total elapsed]")

    with open(OUTPUT_JSON, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {OUTPUT_JSON}")

    print("\n=== SUMMARY ===")
    for res in all_results:
        print(f"(x={res['x']}, y={res['y']}): {res['result']} -- "
              f"characteristic={res['characteristic']} ({res['char_frac']}), "
              f"secondary={res['secondary']} ({res['secondary_frac']}), "
              f"erratic_frac={res['erratic_frac']:.2f}")