"""
Memories in a modular network. Usage: python run_modular.py separate|linked [mu,mu,...]   -> raw/mod_MODE_MU.npz

Four modules of 50 oscillators, consecutive on the ring (N = 200, ring length 1), mean degree 20. A share mu of all links joins two different
modules; the total number of links is fixed, so mu = 0 is four isolated modules and mu = 0.75 is close to a plain random graph.
20 random oscillators of each module are its memory. All four are stored in the same 300 time units.
  separate  each memory has its own rhythm phase, redrawn every 10 units, so nothing but chance relates them
  linked    memories 0 and 1 always share the phase (one event spread over two modules); 2 and 3 have their own
CUE      7 of the 20 cells of memory 0. Scored: uncued cells of memory 0, memory 1, memories 2 and 3, unstored cells of module 0, of the rest.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys

import numpy as np

from run_sparse import CONDS, D_STORE, EPS_STORE, F0, T_STORE, go, recall, score
from sparse_model import Graph, ring, run

N, NMOD, MM, QQ, DEG = 200, 4, 20, 7, 20
MUS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.75)
D_REC = (0.05, 0.10)
REPS = 6
N_NET = int(os.environ.get("N_NET", "40"))
MOD = np.repeat(np.arange(NMOD), N // NMOD)


def modular(mu, seed):
    """fixed number of links: mu * E drawn at random between modules, the rest at random inside modules (equal share per module)"""
    r = np.random.default_rng([seed, 2])
    E = N * DEG // 2
    i, j = np.triu_indices(N, 1)
    same = MOD[i] == MOD[j]
    nx = int(round(mu * E))
    pick = [r.choice(np.flatnonzero(~same), nx, replace=False)]
    left = np.full(NMOD, (E - nx) // NMOD); left[:(E - nx) % NMOD] += 1
    pick += [r.choice(np.flatnonzero(same & (MOD[i] == m)), left[m], replace=False) for m in range(NMOD)]
    e = np.concatenate(pick)
    A = np.zeros((N, N), bool)
    A[i[e], j[e]] = A[j[e], i[e]] = True
    return A


def job(a):
    mode, mu, cond, net = a
    rule, v0, al = CONDS[cond]
    r = np.random.default_rng(11000 + net)
    om, th = r.normal(1.0, 0.01, N), r.uniform(0, 2 * np.pi, N)
    mem = np.array([50 * m + r.permutation(50)[:MM] for m in range(NMOD)])
    nb = T_STORE // 10
    ph = r.uniform(0, 2 * np.pi, (nb, NMOD))
    if mode == "linked":
        ph[:, 1] = ph[:, 0]
    F, phi = np.zeros((nb, N)), np.zeros((nb, N))
    for m in range(NMOD):
        F[:, mem[m]] = F0
        phi[:, mem[m]] = ph[:, m:m + 1]
    g = Graph(modular(mu, 11000 + net), ring(N), DEG)
    ne = len(g.d)
    _, K, v = run(g, th, om, np.zeros(ne), np.full(ne, v0), F, D_STORE, rule, [True] * nb, [10] * nb, net, EPS_STORE, alpha_v=al, phi=phi)
    stored = np.isin(np.arange(N), mem)
    un = [np.flatnonzero(~stored & (MOD == 0)), np.flatnonzero(~stored & (MOD > 0))]
    sets = [mem[0, QQ:], mem[1], mem[2], mem[3], *un]
    key, res = f"{mode}|{mu:g}|{cond}", {}
    for D in D_REC:
        for c in ("cue", "none") if mode == "separate" and mu in (0.0, 0.75) else ("cue",):
            x = [score(recall(g, rule, om, K, v, mem[0, :QQ] if c == "cue" else [], D, net, q), sets) for q in range(REPS)]
            res[f"R|{key}|{c}|{D:g}"] = np.array([y[0] for y in x])
            res[f"g|{key}|{c}|{D:g}"] = np.array([[y[1][s].mean() for s in sets] for y in x])   # group phasor relative to the cue
    lab = np.full(N, -1); lab[mem.ravel()] = np.repeat(np.arange(NMOD), MM)
    def block(a_, b_):
        s = np.isin(lab[g.dst], a_) & np.isin(lab[g.src], b_) & ((MOD[g.dst] == MOD[g.src]) if a_ == b_ else True)
        return [np.nan] * 4 if not s.any() else [s.sum(), K[s].mean(), np.abs(K[s]).mean(), v[s].mean()]
    res[f"kv|{key}"] = np.array([block([0], [0]), block([1], [0]), block([2, 3], [0])], float)
    return res


if __name__ == "__main__":
    mode = sys.argv[1]
    for mu in ([float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else MUS):
        go(job, [(mode, mu, c, n) for n in range(N_NET) for c in (CONDS if mode == "separate" else ("fixed", "pairwise", "glial_s", "updown"))], f"mod_{mode}_{mu:g}")
