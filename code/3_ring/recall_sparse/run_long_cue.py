"""Modular networks with a long cue (400 instead of 80 time units): do sparse links carry recall or leakage if given time? -> raw/long_cue.npz
Storage and seeds as run_modular.py; D = 0.05, 4 repeats, 24 networks. Phasors are averaged over 20-unit windows of the cue."""
import run_modular as R
import sys
import numpy as np
from run_modular import CONDS, D_STORE, DEG, EPS_STORE, F0, MM, MOD, N, NMOD, QQ, T_STORE, Graph, go, modular, ring, run

def job(a):
    mode, mu, cond, net = a
    rule, v0, al = CONDS[cond]
    r = np.random.default_rng(11000 + net)
    om, th = r.normal(1.0, 0.01, N), r.uniform(0, 2 * np.pi, N)
    mem = np.array([50 * m + r.permutation(50)[:MM] for m in range(NMOD)])
    nb = T_STORE // 10; ph = r.uniform(0, 2 * np.pi, (nb, NMOD))
    if mode == "linked": ph[:, 1] = ph[:, 0]
    F, phi = np.zeros((nb, N)), np.zeros((nb, N))
    for m in range(NMOD): F[:, mem[m]] = F0; phi[:, mem[m]] = ph[:, m:m + 1]
    g = Graph(modular(mu, 11000 + net), ring(N), DEG); ne = len(g.d)
    _, K, v = run(g, th, om, np.zeros(ne), np.full(ne, v0), F, D_STORE, rule, [True] * nb, [10] * nb, net, EPS_STORE, alpha_v=al, phi=phi)
    F = np.zeros((2, N)); F[1, mem[0, :QQ]] = F0
    out = []
    for q in range(4):
        r = np.random.default_rng(90000 + net + 1000 * q)
        o, _, _ = run(g, r.uniform(0, 2 * np.pi, N), om, K, v, F, 0.05, rule, [False] * 2, (60, 400), 500 + net + 1000 * q, EPS_STORE)
        z = np.exp(1j * (o - np.arange(len(o))[:, None] * 0.2))
        out.append([z[:, s].mean(1).reshape(-1, 100).mean(1) for s in (mem[0, QQ:], mem[1], mem[2], mem[3])])
    return {f"{mode}|{mu:g}|{cond}": np.array(out, np.complex64)}       # repeats, sets, windows

if __name__ == "__main__":
    go(job, [(m, .05, c, n) for n in range(24) for m in ("linked", "separate") for c in ("fixed", "pairwise", "glial_s", "updown")], "long_cue")
