"""
Store-and-cue recall on small-world graphs. Usage: python run_sparse.py   -> raw/small_world.npz

Protocol, seeds, stored and cued cells exactly as ../recall_store_cue/run_recall.py (store 300, rest 60, cue 80; 30 of 100 stored, 10 cued),
so network n here and there has the same omega, stored group and first recall. Every recall is repeated REPS times per network with new
starting phases and noise. The graph has its own random stream.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "..", "results", "3_ring", "recall_sparse"))   # results folder of this repository
sys.path.insert(0, os.path.join(HERE, "..", "small_world"))
from sparse_model import DT, REC, V_INIT, Graph, ring, run   # noqa: E402
from sw_model import graph as ws_graph                         # noqa: E402

N, M, Q, F0, D_STORE, EPS_STORE = 100, 30, 10, 2.0, 0.2, 0.02
T_STORE, PHASES = 300, (60, 80)
T = np.arange(int(sum(PHASES) / DT) // REC) * REC * DT
LATE = T >= 100
D_RECALL = (0.05, 0.10)
REPS = 4
N_NET = int(os.environ.get("N_NET", "48"))
# name: (rule, v0, alpha_v). glial_s: signal divided by the stored fraction 0.3, as in the two-memory test
CONDS = {"fixed": ("fixed", V_INIT, 1.0), "fixed_fast": ("fixed", 0.5, 1.0), "pairwise": ("pairwise", V_INIT, 1.0),
         "glial": ("glial", V_INIT, 1.0), "glial_s": ("glial", V_INIT, 1 / 0.3), "updown": ("updown", V_INIT, 1.0)}
# (k, p, variant): density at p = 1, rewiring at k = 10, T = shortcuts keep the short length of the edge they replaced
GRAPHS = {"full": (99, 0, "G"), "k40_p1": (40, 1.0, "G"), "k20_p1": (20, 1.0, "G"), "k10_p1": (10, 1.0, "G"), "k10_p0.3": (10, 0.3, "G"),
          "k10_p0.1": (10, 0.1, "G"), "k10_p0": (10, 0.0, "G"), "k10_p1_T": (10, 1.0, "T")}


def make_graph(name, net):
    k, p, var = GRAPHS[name]
    if name == "full":
        return Graph(~np.eye(N, dtype=bool), ring(N), N)      # norm N, as in the all-to-all test
    A, dT = ws_graph(k, p, 7000 + net)
    return Graph(A, ring(N) if var == "G" else dT, k)


def score(ph, sets):
    """late in the cue: mean R of each set, and the mean phasor of every oscillator relative to the cue"""
    z = np.exp(1j * ph[LATE])
    return np.array([np.abs(z[:, s].mean(1)).mean() for s in sets], np.float32), z.mean(0).astype(np.complex64)


def recall(g, rule, om, K, v, cued, D, net, rep, F0=F0):
    r = np.random.default_rng(90000 + net + 1000 * rep)
    F = np.zeros((2, g.n)); F[1, cued] = F0
    o, _, _ = run(g, r.uniform(0, 2 * np.pi, g.n), om, K, v, F, D, rule, [False] * 2, PHASES, 500 + net + 1000 * rep, EPS_STORE)
    return o - T[:, None]


def job(a):
    gname, cond, net = a
    rule, v0, al = CONDS[cond]
    r = np.random.default_rng(7000 + net)
    om, perm, th = r.normal(1.0, 0.01, N), r.permutation(N), r.uniform(0, 2 * np.pi, N)
    g = make_graph(gname, net)
    F = np.zeros((1, N)); F[0, perm[:M]] = F0
    ne = len(g.d)
    _, K, v = run(g, th, om, np.zeros(ne), np.full(ne, v0), F, D_STORE, rule, [True], [T_STORE], net, EPS_STORE, alpha_v=al)
    sets = [perm[Q:M], perm[M:]]
    var = [("learned", K, v)]
    ins = np.isin(np.arange(N), perm[:M])
    AA = ins[g.dst] & ins[g.src]
    if cond == "pairwise" and AA.any():
        w = v.copy(); w[AA] = np.random.default_rng(net).permutation(v[AA])   # same speeds, wrong axons (stored-to-stored edges)
        var += [("v_reset", K, np.full(ne, V_INIT)), ("v_shuffled", K, w)]
    if cond == "fixed":
        var += [("untrained", np.zeros(ne), v)]
    key, res = f"{gname}|{cond}", {}
    for name, k, w in var:
        for D in D_RECALL:
            for c in ("cue", "none") if name == "learned" else ("cue",):
                x = [score(recall(g, rule, om, k, w, perm[:Q] if c == "cue" else [], D, net, q), sets) for q in range(REPS)]
                res[f"R|{key}|{name}|{c}|{D:g}"] = np.array([y[0] for y in x])
                res[f"z|{key}|{name}|{c}|{D:g}"] = np.array([y[1] for y in x])
    long_ = g.d > 0.15
    m = lambda x, s: x[s].mean() if s.any() else np.nan
    res[f"kv|{key}"] = np.array([m(K, AA), m(np.abs(K), AA), m(v, AA), m(v, AA & long_), m(v, AA & ~long_), m(g.d, AA),
                                 (K * np.cos(g.d / v))[AA].sum() / g.norm / M, m(np.abs(K), ~AA), v[AA].std() if AA.any() else np.nan])
    cu = np.isin(np.arange(N), perm[:Q])
    res[f"nb|{key}"] = np.array([np.bincount(g.dst[ins[g.src]], minlength=N), np.bincount(g.dst[cu[g.src]], minlength=N)])
    res[f"perm|{key}"] = perm
    return res


def go(job, jobs, out):
    t0, acc = time.time(), {}
    with Pool(4) as pool:
        for r in pool.imap(job, jobs):
            for k, x in r.items():
                acc.setdefault(k, []).append(x)
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "raw", out + ".npz"), **{k: np.array(x) for k, x in acc.items()})
    print(out, "done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else list(GRAPHS)
    for gname in names:
        go(job, [(gname, c, n) for n in range(N_NET) for c in CONDS], "sw_" + gname)
