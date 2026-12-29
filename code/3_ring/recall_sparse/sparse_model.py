r"""
Store-and-cue recall on a sparse graph: ../recall_store_cue/recall_model.py with coupling, learning of K and learning of v only on the edges
of a graph, and the sum over inputs divided by the mean degree k (`norm`) instead of N.

    dtheta_i = [omega_i - (1/k) sum_{j->i} K_ij sin(theta_i(t) - theta_j(t - d_ij/v_ij)) + F_i sin(Omega t + phi_i - theta_i)] dt + sqrt(2D) dW_i
    A_i = |(1/k) sum_{j->i} K_ij exp(i theta_j(t - tau_ij))|          (glial and up/down rules, i receives)

`python sparse_model.py check` compares the complete graph (norm = N) with the all-to-all kernel, all four speed rules, drive and noise on.
"""
import os
import sys

import numpy as np
from numba import njit

DT, REC, V_INIT = 0.01, 20, 0.14
ALPHA_S, EPS_V, RHO, V_MAX = 1.0, 0.05, 4.0, 1.0
CODE = {"fixed": 0, "pairwise": 1, "glial": 2, "updown": 3}
FLOOR = {"fixed": 0.1, "pairwise": 0.1, "glial": 0.1, "updown": 0.02}


@njit(cache=True, fastmath=True)
def _run(theta0, omega, ptr, nbr, d, norm, K, v, F, phi, Omega, D, rule, plastic, steps, dt, eps_s, alpha_s, eps_v, alpha_v, rho,
         v_max, v_min, buf_len, rec, seed):
    np.random.seed(seed)
    n, ne = theta0.shape[0], nbr.shape[0]
    K, v = K.copy(), v.copy()
    fc = np.empty((buf_len, n)); fs = np.empty((buf_len, n))
    for k in range(buf_len):                      # free-running history
        for i in range(n):
            ph = theta0[i] + omega[i] * (k - buf_len + 1) * dt
            fc[k, i] = np.cos(ph); fs[k, i] = np.sin(ph)
    fcf, fsf = fc.ravel(), fs.ravel()             # views on the same memory
    theta, dth = theta0.copy(), np.empty(n)
    out = np.empty((steps.sum() // rec, n))
    off = np.empty(ne, dtype=np.int64)
    for e in range(ne):
        off[e] = min(int(d[e] / v[e] / dt + 0.5), buf_len - 1)
    amp, t = np.sqrt(2 * D * dt), 0
    for p in range(steps.shape[0]):
        learn = plastic[p]
        for _ in range(steps[p]):
            slot = t % buf_len
            if t % rec == 0:
                out[t // rec] = theta
            for i in range(n):                    # write first: zero delay reads theta(t)
                fc[slot, i] = np.cos(theta[i]); fs[slot, i] = np.sin(theta[i])
            for i in range(n):
                ci, si = fc[slot, i], fs[slot, i]
                acc = zr = zi = 0.0
                if not learn:                     # frozen K and v: simple loop the compiler can vectorise
                    for e in range(ptr[i], ptr[i + 1]):
                        row = slot - off[e]
                        row += buf_len * (row < 0)
                        q = row * n + nbr[e]
                        acc += K[e] * (ci * fsf[q] - si * fcf[q])
                for e in range(ptr[i], ptr[i + 1] if learn else ptr[i]):
                    row = slot - off[e]
                    row = row + buf_len if row < 0 else row
                    cj, sj, k = fc[row, nbr[e]], fs[row, nbr[e]], K[e]
                    acc -= k * (si * cj - ci * sj)
                    if learn:
                        zr += k * cj; zi += k * sj
                        c = ci * cj + si * sj
                        K[e] += dt * eps_s * (alpha_s * c - k)
                        if rule == 1:
                            v[e] = max(v[e] + dt * eps_v * (alpha_v * c - v[e]), v_min)
                            off[e] = min(int(d[e] / v[e] / dt + 0.5), buf_len - 1)
                dth[i] = omega[i] + acc / norm
                if F[p, i] != 0.0:
                    dth[i] += F[p, i] * np.sin(Omega * t * dt + phi[p, i] - theta[i])
                if learn and rule > 1:
                    A = np.sqrt(zr * zr + zi * zi) / norm
                    for e in range(ptr[i], ptr[i + 1]):
                        g = alpha_v * A - v[e] if rule == 2 else rho * A * (v_max - v[e]) - (v[e] - v_min)
                        v[e] = max(v[e] + dt * eps_v * g, v_min)
                        off[e] = min(int(d[e] / v[e] / dt + 0.5), buf_len - 1)
            for i in range(n):
                theta[i] += dt * dth[i]
                if amp > 0:
                    theta[i] += amp * np.random.normal()
            t += 1
    return out, K, v


class Graph:
    """edges as (dst = receiver, src = sender), sorted by receiver"""
    def __init__(self, A, d, norm):
        self.n, self.norm = len(A), float(norm)
        self.dst, self.src = np.nonzero(A)
        self.ptr = np.concatenate(([0], np.cumsum((A > 0).sum(1).astype(np.int64))))
        self.d = d[self.dst, self.src].astype(float)


def run(g, theta0, omega, K, v, F, D, rule, plastic, durations, seed, eps_s, alpha_v=1.0, phi=None):
    F = np.atleast_2d(np.asarray(F, float))
    phi = np.zeros_like(F) if phi is None else np.asarray(phi, float)
    v_min = FLOOR[rule]
    buf = int(np.ceil(g.d.max() / min(v_min, v.min()) / DT)) + 3
    steps = np.array([int(round(x / DT)) for x in durations], dtype=np.int64)
    return _run(theta0, omega, g.ptr, g.src.astype(np.int64), g.d, g.norm, K, v, F, phi, 1.0, float(D), CODE[rule],
                np.array(plastic, dtype=np.bool_), steps, DT, eps_s, ALPHA_S, EPS_V, alpha_v, RHO, V_MAX, v_min, buf, REC, seed)


def ring(n):
    i = np.arange(n)
    raw = np.abs(i[:, None] - i[None]).astype(float)
    return np.minimum(raw, n - raw) / n


def check():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "recall_store_cue"))
    import recall_model as M
    n = 100
    off = ~np.eye(n, dtype=bool)
    g = Graph(off, ring(n), n)
    r = np.random.default_rng(1)
    om, th, F = r.normal(1, .01, n), r.uniform(0, 2 * np.pi, n), np.zeros(n)
    F[r.permutation(n)[:30]] = 2.0
    for rule in CODE:
        a, K1, v1 = M.run(th, om, np.zeros((n, n)), np.full((n, n), V_INIT), np.stack([F, 0 * F]), 0.2, rule, [True, False], [60, 40], 3, eps_s=0.02)
        b, K2, v2 = run(g, th, om, np.zeros(len(g.d)), np.full(len(g.d), V_INIT), np.stack([F, 0 * F]), 0.2, rule, [True, False], [60, 40], 3, 0.02)
        print(f"{rule:9s} max |dK| {np.abs(K1[off] - K2).max():.1e}  max |dv| {np.abs(v1[off] - v2).max():.1e}  max |dtheta| {np.abs(a - b).max():.1e}")


if __name__ == "__main__" and sys.argv[1:] == ["check"]:
    check()
