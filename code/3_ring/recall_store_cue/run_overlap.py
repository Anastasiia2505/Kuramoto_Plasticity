"""
Two stored groups that share cells. Usage: python run_overlap.py   -> raw/overlap.npz

STORE    A and B (30 oscillators each, s of them shared) are driven in turn, 10 time units each, 15 turns each. Every turn gets a new
         random drive phase, so nothing but the shared cells links A to B. Which group is stored last alternates between networks.
CUE      10 oscillators that belong to A only. REST, CUE, RELEASE and all other settings as in run_recall.py.
Sets scored: A only (not cued), shared, B only, in neither group.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from recall_model import N, run
from run_recall import CONDS, CUE_LATE, D_STORE, EPS_STORE, F0, OUT, M, Q, T, curves, recall, setup, timing

SHARED = tuple(int(x) for x in os.environ.get("SHARED", "0,6,12,15").split(","))
D_OV = tuple(float(x) for x in os.environ.get("D_OV", "0.05,0.07").split(","))
N_NET = int(os.environ.get("N_NET", "40"))
ALPHA_STORE = float(os.environ.get("ALPHA_STORE", "1"))   # 3.33 = glial signal divided by the group size (30) instead of N (100)
BLOCK, TURNS = 10, 30


def groups(perm, s):
    """cued, A only (not cued), shared, B only, neither"""
    a = M - s
    return perm[:Q], perm[Q:a], perm[a:M], perm[M:M + a], perm[M + a:]


def store2(cond, net, s):
    rule, v0 = CONDS[cond]
    r, om, perm = setup(net)
    cue, au, sh, b, _ = groups(perm, s)
    F, phi = np.zeros((TURNS, N)), np.repeat(r.uniform(0, 2 * np.pi, (TURNS, 1)), N, 1)
    first = net % 2
    F[first::2, np.r_[cue, au, sh].astype(int)[:, None]] = F0
    F[1 - first::2, np.r_[sh, b].astype(int)[:, None]] = F0
    _, K, v = run(r.uniform(0, 2 * np.pi, N), om, np.zeros((N, N)), np.full((N, N), v0), F, D_STORE, rule,
                  [True] * TURNS, [BLOCK] * TURNS, net, eps_s=EPS_STORE, phi=phi, alpha_v=ALPHA_STORE)
    return om, perm, K, v


def job(a):
    cond, net, s = a
    om, perm, K, v = store2(cond, net, s)
    g = groups(perm, s)
    cue, sets = g[0], [x for x in g[1:]]
    res = {}
    A, B = np.r_[g[0], g[1]], g[3]                # A only, B only
    d = np.abs(np.arange(N)[:, None] - np.arange(N)[None]); d = np.minimum(d, N - d) / N
    eff = K * np.cos(d / v)                       # pull of j on i when both are in phase
    lab = {"A": A, "S": g[2], "B": B, "0": g[4]}
    res[f"kv|{cond}|{s}"] = np.array([[(eff[np.ix_(x, y)].sum() / N / max(len(x), 1), v[np.ix_(x, y)].mean() if len(x) and len(y) else np.nan)
                                       for y in lab.values()] for x in lab.values()])
    for D in D_OV:
        for c in ("cue", "none"):
            ph = recall(cond, om, K, v, cue if c == "cue" else [], D, net)
            res[f"curve|{cond}|{s}|{c}|{D:g}"] = np.stack([curves(ph, x) if len(x) else np.full((2, len(T)), np.nan, np.float32) for x in sets])
            res[f"z|{cond}|{s}|{c}|{D:g}"] = np.array([np.exp(1j * ph[CUE_LATE][:, x]).mean() if len(x) else np.nan for x in sets])
            if c == "cue":
                res[f"prof|{cond}|{s}|{D:g}"] = np.array([np.angle(np.exp(1j * ph[e * 5 - 25:e * 5]).mean(0)) for e in (60, 140)])
    res[f"perm|{cond}|{s}"] = perm
    return res


if __name__ == "__main__":
    conds = os.environ.get("ONLY", ",".join(CONDS)).split(",")
    jobs = [(c, n, s) for n in range(N_NET) for c in conds for s in SHARED]
    t0, acc = time.time(), {}
    with Pool(4) as pool:
        for r in pool.imap(job, jobs):
            for k, x in r.items():
                acc.setdefault(k, []).append(x)
    out = sys.argv[1] if len(sys.argv) > 1 else "overlap"
    np.savez_compressed(os.path.join(OUT, "raw", out + ".npz"), **{k: np.array(x) for k, x in acc.items()})
    print("done", round(time.time() - t0), "s")
