"""
Store, rest, cue, release. Usage: python run_recall.py single|cuesize|plastic|storefast|pair   -> raw/NAME.npz

STORE    300 time units: 30 random oscillators get a common rhythm (F = 2), noise D = 0.2, K from 0, v from v0, K and v learn.
REST     60 units: phases scrambled, drive off, K and v frozen.
CUE      80 units: 10 of the 30 get the rhythm again.     RELEASE  40 units: drive off.
Each recall is run twice with the same phases and noise, with and without the cue.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from recall_model import DT, N, REC, V_INIT, run

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "..", "results", "3_ring", "recall_store_cue"))   # results folder of this repository
M, Q, F0, D_STORE, EPS_STORE = 30, 10, 2.0, 0.2, 0.02
T_STORE, PHASES = 300, (60, 80, 40)
CONDS = {"fixed": ("fixed", V_INIT), "fixed_fast": ("fixed", 0.5), "pairwise": ("pairwise", V_INIT),
         "glial": ("glial", V_INIT), "updown": ("updown", V_INIT)}
D_RECALL = (0.05, 0.10, 0.14, 0.18, 0.22)
N_NET = int(os.environ.get("N_NET", "32"))
T = np.arange(int(sum(PHASES) / DT) // REC) * REC * DT
CUE_LATE = (T >= 100) & (T < 140)
REST_LATE = (T >= 20) & (T < 60)


def setup(net):
    r = np.random.default_rng(7000 + net)
    return r, r.normal(1.0, 0.01, N), r.permutation(N)


def store(cond, net, eps_s=EPS_STORE, pair=False):
    rule, v0 = CONDS[cond]
    r, om, perm = setup(net)
    th = r.uniform(0, 2 * np.pi, N)
    K, v = np.zeros((N, N)), np.full((N, N), v0)
    if not pair:
        F = np.zeros((1, N)); F[0, perm[:M]] = F0
        o, K, v = run(th, om, K, v, F, D_STORE, rule, [True], [T_STORE], net, eps_s=eps_s)
    else:                                         # both assemblies driven, relative phase redrawn every 10 units
        nb = T_STORE // 10
        F = np.zeros((nb, N)); F[:, perm[:2 * M]] = F0
        phi = np.zeros((nb, N))
        phi[:, perm[:M]] = r.uniform(0, 2 * np.pi, (nb, 1))
        phi[:, perm[M:2 * M]] = r.uniform(0, 2 * np.pi, (nb, 1))
        o, K, v = run(th, om, K, v, F, D_STORE, rule, [True] * nb, [10] * nb, net, eps_s=eps_s, phi=phi)
    return om, perm, K, v, o


def recall(cond, om, K, v, cued, D, net, plastic=False):
    r = np.random.default_rng(90000 + net)
    F = np.zeros((3, N)); F[1, cued] = F0
    o, K1, _ = run(r.uniform(0, 2 * np.pi, N), om, K, v, F, D, CONDS[cond][0], [plastic] * 3, PHASES, 500 + net,
                   eps_s=EPS_STORE)
    return o - T[:, None]                         # phase relative to the rhythm of the cue


def curves(ph, S):
    """order parameter R(t) and signed alignment with the cue of the set S"""
    z = np.exp(1j * ph[:, S]).mean(1)
    return np.array([np.abs(z), z.real], dtype=np.float32)


def timing(ph, S):
    """late in the cue: phase offset of each oscillator from the cue, and how well it is locked"""
    z = np.exp(1j * ph[CUE_LATE][:, S]).mean(0)
    return np.array([np.angle(z), np.abs(z)], dtype=np.float32)


def job(a):
    mode, cond, net = a
    om, p, K, v, o = store(cond, net, 0.1 if mode == "storefast" else EPS_STORE, mode == "pair")
    cue, unc, non = p[:Q], p[Q:M], p[2 * M:] if mode == "pair" else p[M:]
    A, off = p[:M], ~np.eye(N, dtype=bool)
    part = {"AA": off & np.isin(np.arange(N), A)[:, None] & np.isin(np.arange(N), A)[None],
            "Ax": np.isin(np.arange(N), A)[:, None] & ~np.isin(np.arange(N), A)[None],
            "xA": ~np.isin(np.arange(N), A)[:, None] & np.isin(np.arange(N), A)[None],
            "xx": off & ~np.isin(np.arange(N), A)[:, None] & ~np.isin(np.arange(N), A)[None]}
    stats = [[np.abs(K[m]).mean(), v[m].mean(), v[m].std()] for m in part.values()]
    out, tim = {}, {}
    if mode in ("single", "storefast", "pair", "plastic"):
        for iD, D in enumerate(D_RECALL if mode == "single" else (0.10, 0.14, 0.18)):
            vars_ = [("learned", K, v)]
            if mode == "single":
                if cond == "fixed":               # K = 0: the same run for every rule
                    vars_ += [("untrained", np.zeros((N, N)), v)]
                else:
                    vars_ += [("v_reset", K, np.full((N, N), V_INIT))]
            for name, k, w in vars_:
                for c in ("cue", "none"):
                    ph = recall(cond, om, k, w, cue if c == "cue" else [], D, net, mode == "plastic")
                    sets = [unc, non] + ([p[M:2 * M]] if mode == "pair" else [])
                    out[name, c, iD] = np.stack([curves(ph, s) for s in sets])
                    if c == "cue":
                        tim[name, iD] = timing(ph, unc)
    if mode == "cuesize":
        for iq, q in enumerate((3, 6, 10, 15)):
            for c in ("cue", "none"):
                ph = recall(cond, om, K, v, p[:q] if c == "cue" else [], 0.14, net)
                out["learned", c, iq] = np.stack([curves(ph, p[15:M]), curves(ph, non)])
                if c == "cue":
                    tim["learned", iq] = timing(ph, p[15:M])
    res = {f"curve|{cond}|{'|'.join(map(str, k))}": x for k, x in out.items()}
    res.update({f"time|{cond}|{'|'.join(map(str, k))}": x for k, x in tim.items()})
    res[f"kv|{cond}"] = np.array(stats)
    return net, res


if __name__ == "__main__":
    mode = sys.argv[1]
    jobs = [(mode, c, n) for n in range(N_NET) for c in CONDS]
    t0, acc = time.time(), {}
    with Pool(int(os.environ.get("PROCS", "4"))) as pool:
        for net, r in pool.imap(job, jobs):
            for k, x in r.items():
                acc.setdefault(k, []).append(x)
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "raw", mode + ".npz"), **{k: np.array(x) for k, x in acc.items()})
    print(mode, "done", round(time.time() - t0), "s")
