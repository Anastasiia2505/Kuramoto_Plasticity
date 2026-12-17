import os
import sys
import json
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Figure 7 (Scenario III, pairwise-Hebbian velocity) replication with the
# paper's ensemble voting rule, on the full (alpha_v, eps_v) grid.
#
# Per grid point: N_TRIALS simulations with different random initial
# conditions, then:
#   - characteristic state = most frequent (m, cluster) label
#   - if characteristic is in >= 70% of trials: done
#   - else secondary = a different state in >= 50% of the REMAINING trials
#   - no such secondary: "uncharacterizable" (white disk)
#   - more than half of the trials individually erratic: "erratic" (gray disk)
# Judgment calls (the paper does not give numbers): the 70% / 50% fractions
# use all trials as the denominator for the characteristic state and the
# non-characteristic trials as the denominator for the secondary state; the
# whole-point "erratic" cutoff is "more than half of trials erratic".
#
# The run is resumable. Every finished trial is appended to TRIALS_FILE, so if
# you stop it (Ctrl+C) and rerun the same command it continues where it left
# off. Delete TRIALS_FILE to start from scratch.
#
# Usage:
#   python ring_figure7_grid_voting.py            full run (11x11 grid, 15 trials)
#   python ring_figure7_grid_voting.py --plot     only rebuild the plot from saved trials
#   SMOKE=1 python ring_figure7_grid_voting.py    tiny fast test of the whole pipeline

SMOKE = os.environ.get("SMOKE") == "1"

# ---- model and protocol (paper's Table I/II, Scenario III) -----------------
N = 20 if SMOKE else 100
L = 1.0
OMEGA_MEAN = 1.0
OMEGA_STD = 0.1
DT = 0.01
T_steps = 800 if SMOKE else 19000       # paper: 19000 steps of interest
window_steps = 50 if SMOKE else 100     # paper: last 100 time steps
settle = T_steps - window_steps

EPS_S = 0.1
ALPHA_S = 1.0
V_INIT = 0.14
V_MIN = 0.1
V_MAX = 1e4

M_CANDIDATES = [0, 0.5, 1, 1.5, 2]
ERRATIC_THRESHOLD = 0.3

# ---- sweep settings --------------------------------------------------------
N_TRIALS = 3 if SMOKE else 15
BASE_SEED = 2000                         # trial k uses seed BASE_SEED + k
ALPHA_V_VALUES = np.linspace(0, 10, 3 if SMOKE else 11)
EPS_V_VALUES = np.linspace(0, 0.10, 3 if SMOKE else 11)
N_WORKERS = max(1, (os.cpu_count() or 1))

TAG = "smoke" if SMOKE else "grid"
TRIALS_FILE = f"ring_figure7_{TAG}_trials.jsonl"
RESULT_JSON = f"ring_figure7_{TAG}_voting.json"
MAP_PNG = f"ring_figure7_{TAG}_voting_map.png"

# ---- ring geometry (paper's normalization, Eqs 2-3) -------------------------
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


def run_single(alpha_v, eps_v, seed):
    rng = np.random.default_rng(seed)
    omega = rng.normal(OMEGA_MEAN, OMEGA_STD, N)
    theta = rng.uniform(0, 2 * np.pi, N)

    K = np.full((N, N), ALPHA_S)
    np.fill_diagonal(K, 0)
    v = np.full((N, N), V_INIT)
    np.fill_diagonal(v, 1.0)
    delay_steps = delay_steps_from_v(v)

    # closed-form stand-in for the paper's 1000 non-interacting steps
    buffer = np.zeros((buffer_len, N))
    for k in range(buffer_len):
        buffer[k] = theta + omega * (k - buffer_len) * DT

    window = []
    for t in range(T_steps):
        slot = t % buffer_len
        row_idx = (slot - delay_steps) % buffer_len
        theta_delayed = buffer[row_idx, col_idx]

        diff = theta[:, None] - theta_delayed          # phi_i(t) - phi_j(t - tau_ij)
        dtheta = omega + ((K / N) * np.sin(-diff)).sum(axis=1)   # Eq. 1
        dK = EPS_S * (ALPHA_S * np.cos(diff) - K)                # Eq. 4
        np.fill_diagonal(dK, 0)
        dv = eps_v * (alpha_v * np.cos(diff) - v)                # Eq. 5
        np.fill_diagonal(dv, 0)

        buffer[slot] = theta.copy()
        theta = theta + DT * dtheta
        K = K + DT * dK
        v = np.clip(v + DT * dv, V_MIN, V_MAX)
        np.fill_diagonal(v, 1.0)
        delay_steps = delay_steps_from_v(v)

        if t >= settle:
            window.append(theta.copy())
    return np.array(window)


def mode_scores(theta_window):
    """r1 (single) and r2 (double) for every (m, sign), averaged over the window."""
    j = np.arange(N)
    out = {}
    for m in M_CANDIDATES:
        for sign in ([1.0] if m == 0 else [1.0, -1.0]):
            ph = sign * 2 * np.pi * m * j / N
            z1 = np.mean(np.exp(1j * (theta_window + ph[None, :])), axis=1)
            zp = np.mean(np.exp(2j * (theta_window + ph[None, :])), axis=1)
            out[(m, sign)] = (np.abs(z1).mean(), np.abs(zp - z1 ** 2).mean())
    return out


def classify_state(theta_window):
    best_val, best_key = -1.0, None
    for (m, _sign), (r1, r2) in mode_scores(theta_window).items():
        if r1 > best_val:
            best_val, best_key = r1, (m, "s")
        if r2 > best_val:
            best_val, best_key = r2, (m, "d")
    if best_val < ERRATIC_THRESHOLD:
        return "erratic", best_val
    return f"{best_key[0]},{best_key[1]}", best_val


def self_check():
    """Synthetic traveling waves must be classified correctly, both windings."""
    rng = np.random.default_rng(0)
    ok = True
    for m in (1, 2):
        for sign in (1, -1):
            base = rng.uniform(0, 2 * np.pi)
            th = base - sign * 2 * np.pi * m * np.arange(N) / N
            tw = np.tile(th, (window_steps, 1)) + 0.02 * rng.standard_normal((window_steps, N))
            key, val = classify_state(tw)
            if key != f"{m},s":
                print(f"SELF-CHECK FAIL: m={m} sign={sign} -> {key} ({val:.2f})")
                ok = False
    if not ok:
        sys.exit(1)
    print("self-check passed (synthetic +m and -m waves classified correctly)")


def vote(labels):
    """Apply the paper's ensemble rule to a list of per-trial labels."""
    n = len(labels)
    n_err = sum(1 for k in labels if k == "erratic")
    erratic_frac = n_err / n
    base = dict(erratic_frac=erratic_frac, n_trials=n)
    if erratic_frac > 0.5:
        return dict(result="erratic", characteristic=None, char_frac=None,
                    secondary=None, secondary_frac=None, **base)
    counts = Counter(k for k in labels if k != "erratic")
    characteristic, c = counts.most_common(1)[0]
    char_frac = c / n
    if char_frac >= 0.70:
        return dict(result="characterized", characteristic=characteristic,
                    char_frac=char_frac, secondary=None, secondary_frac=None, **base)
    rest = [k for k in labels if k != characteristic]
    if rest:
        sec, s = Counter(rest).most_common(1)[0]
        if sec != "erratic" and s / len(rest) >= 0.50:
            return dict(result="characterized_with_secondary",
                        characteristic=characteristic, char_frac=char_frac,
                        secondary=sec, secondary_frac=s / n, **base)
    return dict(result="uncharacterizable", characteristic=characteristic,
                char_frac=char_frac, secondary=None, secondary_frac=None, **base)


def work(args):
    ai, ei, trial = args
    a, e = float(ALPHA_V_VALUES[ai]), float(EPS_V_VALUES[ei])
    tw = run_single(a, e, BASE_SEED + trial)
    key, val = classify_state(tw)
    sc = mode_scores(tw)
    return dict(ai=ai, ei=ei, trial=trial, alpha_v=a, eps_v=e, label=key,
                coh=float(val), r1_m0=float(sc[(0, 1.0)][0]), r2_m0=float(sc[(0, 1.0)][1]))


def load_done():
    done = []
    if os.path.exists(TRIALS_FILE):
        with open(TRIALS_FILE) as f:
            for line in f:
                line = line.strip()
                if line:
                    done.append(json.loads(line))
    return done


def run_sweep():
    done = load_done()
    finished = {(d["ai"], d["ei"], d["trial"]) for d in done}
    todo = [(ai, ei, t)
            for ei in range(len(EPS_V_VALUES))
            for ai in range(len(ALPHA_V_VALUES))
            for t in range(N_TRIALS)
            if (ai, ei, t) not in finished]
    total = len(ALPHA_V_VALUES) * len(EPS_V_VALUES) * N_TRIALS
    print(f"{len(finished)}/{total} trials already done, {len(todo)} to run "
          f"on {N_WORKERS} worker(s)", flush=True)
    if not todo:
        return
    t0 = time.time()
    n_new = 0
    with Pool(N_WORKERS) as pool, open(TRIALS_FILE, "a") as f:
        for res in pool.imap_unordered(work, todo):
            f.write(json.dumps(res) + "\n")
            f.flush()
            n_new += 1
            el = time.time() - t0
            eta = el / n_new * (len(todo) - n_new)
            print(f"[{len(finished) + n_new}/{total}] alpha_v={res['alpha_v']:.1f} "
                  f"eps_v={res['eps_v']:.3f} trial={res['trial']} -> {res['label']} "
                  f"(coh={res['coh']:.2f})  elapsed {el/60:.0f} min, ETA {eta/60:.0f} min",
                  flush=True)


# ---- aggregation and plotting ----------------------------------------------
PALETTE = {"0,s": "#3b4fa0", "0,d": "#e02020", "1,d": "#f2e22a", "1.5,d": "#8ec63f",
           "1,s": "#ff9f1c", "0.5,d": "#ff7fbf", "1.5,s": "#17a589",
           "2,s": "#7d3c98", "2,d": "#a569bd", "0.5,s": "#85c1e9"}
FALLBACK = ["#c0392b", "#16a085", "#8e44ad", "#d35400", "#2980b9", "#27ae60"]
ERRATIC_COLOR = "#999999"


def aggregate():
    done = load_done()
    by_point = {}
    for d in done:
        by_point.setdefault((d["ai"], d["ei"]), []).append(d["label"])
    results = {}
    for (ai, ei), labels in by_point.items():
        r = vote(labels)
        r.update(alpha_v=float(ALPHA_V_VALUES[ai]), eps_v=float(EPS_V_VALUES[ei]))
        results[(ai, ei)] = r
    return results, by_point


def color_for(label, extra):
    if label == "erratic":
        return ERRATIC_COLOR
    if label in PALETTE:
        return PALETTE[label]
    if label not in extra:
        extra[label] = FALLBACK[len(extra) % len(FALLBACK)]
    return extra[label]


def make_outputs():
    results, by_point = aggregate()
    if not results:
        print("no trials found, nothing to plot")
        return
    with open(RESULT_JSON, "w") as f:
        json.dump([dict(ai=k[0], ei=k[1], **v) for k, v in sorted(results.items())], f, indent=2)

    n_a, n_e = len(ALPHA_V_VALUES), len(EPS_V_VALUES)
    da = (ALPHA_V_VALUES[-1] - ALPHA_V_VALUES[0]) / max(n_a - 1, 1)
    de = (EPS_V_VALUES[-1] - EPS_V_VALUES[0]) / max(n_e - 1, 1)
    extra = {}
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    used = set()
    for (ai, ei), r in results.items():
        a, e = r["alpha_v"], r["eps_v"]
        if r["result"] == "erratic":
            main, disk = ERRATIC_COLOR, None
        else:
            main = color_for(r["characteristic"], extra)
            used.add(r["characteristic"])
            disk = None
            if r["result"] == "characterized_with_secondary":
                disk = color_for(r["secondary"], extra)
                used.add(r["secondary"])
            elif r["result"] == "uncharacterizable":
                disk = "white"
        ax.add_patch(plt.Rectangle((a - da / 2, e - de / 2), da, de,
                                   facecolor=mcolors.to_rgb(main), edgecolor="none"))
        if disk is not None:
            ax.plot(a, e, "o", ms=9, mfc=disk, mec="white", mew=1.5)
        if r["result"] == "erratic":
            ax.plot(a, e, "o", ms=9, mfc=ERRATIC_COLOR, mec="white", mew=1.5)
    ax.set_xlim(ALPHA_V_VALUES[0] - da / 2, ALPHA_V_VALUES[-1] + da / 2)
    ax.set_ylim(EPS_V_VALUES[0] - de / 2, EPS_V_VALUES[-1] + de / 2)
    ax.set_xlabel(r"$\alpha_v$")
    ax.set_ylabel(r"$\varepsilon_v$")
    ax.set_title(f"Figure 7 replication, ensemble voting ({N_TRIALS} trials per point)\n"
                 "cell = characteristic state, disk = secondary, white = uncharacterizable, gray = erratic",
                 fontsize=9)
    handles = [plt.Line2D([0], [0], marker="s", color="w", markersize=10,
                          markerfacecolor=color_for(k, extra), label=f"state {{{k}}}")
               for k in sorted(used)]
    handles.append(plt.Line2D([0], [0], marker="s", color="w", markersize=10,
                              markerfacecolor=ERRATIC_COLOR, label="erratic"))
    ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(MAP_PNG, dpi=150, bbox_inches="tight")
    print(f"saved {MAP_PNG} and {RESULT_JSON}")

    print("\ncharacteristic state per point (rows = eps_v from high to low, cols = alpha_v):")
    for ei in range(n_e - 1, -1, -1):
        row = []
        for ai in range(n_a):
            r = results.get((ai, ei))
            if r is None:
                row.append("   --   ")
            elif r["result"] == "erratic":
                row.append("erratic ")
            else:
                tag = r["characteristic"]
                if r["result"] == "characterized_with_secondary":
                    tag += "/" + r["secondary"]
                elif r["result"] == "uncharacterizable":
                    tag += "?"
                row.append(f"{tag:<8}")
        print(f"eps_v={EPS_V_VALUES[ei]:.3f} | " + " ".join(row))


if __name__ == "__main__":
    print(f"N={N}, grid={len(ALPHA_V_VALUES)}x{len(EPS_V_VALUES)}, trials={N_TRIALS}, "
          f"T_steps={T_steps}, window={window_steps}, workers={N_WORKERS}", flush=True)
    self_check()
    if "--plot" not in sys.argv:
        run_sweep()
    make_outputs()