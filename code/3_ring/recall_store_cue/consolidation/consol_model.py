r"""
Slow reference weights for the store-and-cue recall test. Same network equations as ../../recall_sparse/sparse_model.py; learning becomes

    dK/dt     = eps_s (alpha_s cos(theta_i - theta_j') - K)  -  kappa_K (K - K_ref)          fast weight, pulled to its reference
    dK_ref/dt = (K - K_ref) / tau                                                            slow (consolidated) weight
    dv/dt     = eps_v (rule - v)  -  kappa_v (v - v_ref) ,     dv_ref/dt = (v - v_ref) / tau  same idea for the speeds (optional)

kappa_K = g eps_s, kappa_v = g_v eps_v. g = 0 gives back the old model. Learning of K, learning of v, g, g_v and the update of the references
can be set per phase. `python consol_model.py check` compares g = 0 with the old kernel.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys

import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "recall_sparse"))
from sparse_model import ALPHA_S, CODE, DT, EPS_V, FLOOR, REC, RHO, V_INIT, V_MAX, Graph, ring   # noqa: E402,F401


@njit(cache=True, fastmath=True)
def _run(theta0, omega, ptr, nbr, d, norm, K, v, Kr, vr, F, phi, Omega, D, rule, lK, lv, g, gv, slow, itau, steps, dt, eps_s, alpha_s,
         eps_v, alpha_v, rho, v_max, v_min, buf_len, rec, seed):
    np.random.seed(seed)
    n, ne = theta0.shape[0], nbr.shape[0]
    K, v, Kr, vr = K.copy(), v.copy(), Kr.copy(), vr.copy()
    KP = np.empty((steps.shape[0], ne)); VP = np.empty((steps.shape[0], ne))     # K and v at the end of every phase
    fc = np.empty(buf_len * n); fs = np.empty(buf_len * n)
    for k in range(buf_len):                      # free-running history
        for i in range(n):
            ph = theta0[i] + omega[i] * (k - buf_len + 1) * dt
            fc[k * n + i] = np.cos(ph); fs[k * n + i] = np.sin(ph)
    theta, dth = theta0.copy(), np.empty(n)
    out = np.empty((steps.sum() // rec, n))
    off = np.empty(ne, dtype=np.int64)
    for e in range(ne):
        off[e] = min(int(d[e] / v[e] / dt + 0.5), buf_len - 1)
    c, s = np.empty(ne), np.empty(ne)
    amp, t = np.sqrt(2 * D * dt), 0
    for p in range(steps.shape[0]):
        a_k, a_p = dt * eps_s, dt * eps_s * g[p]
        b_k, b_p = dt * eps_v, dt * eps_v * gv[p]
        r = dt * itau * slow[p]
        vary = lv[p] and rule > 0
        for _ in range(steps[p]):
            slot = t % buf_len
            if t % rec == 0:
                out[t // rec] = theta
            for i in range(n):
                fc[slot * n + i] = np.cos(theta[i]); fs[slot * n + i] = np.sin(theta[i])
            for i in range(n):
                ci, si = fc[slot * n + i], fs[slot * n + i]
                lo, hi = ptr[i], ptr[i + 1]
                zr = zi = 0.0
                for e in range(lo, hi):
                    row = slot - off[e]
                    row += buf_len * (row < 0)
                    q = row * n + nbr[e]
                    c[e] = fc[q]; s[e] = fs[q]
                for e in range(lo, hi):
                    zr += K[e] * c[e]; zi += K[e] * s[e]
                dth[i] = omega[i] + (ci * zi - si * zr) / norm
                if F[p, i] != 0.0:
                    dth[i] += F[p, i] * np.sin(Omega * t * dt + phi[p, i] - theta[i])
                if lK[p]:
                    for e in range(lo, hi):
                        k = K[e]
                        K[e] = k + a_k * (alpha_s * (ci * c[e] + si * s[e]) - k) - a_p * (k - Kr[e])
                        Kr[e] += r * (k - Kr[e])
                if vary:
                    A = np.sqrt(zr * zr + zi * zi) / norm
                    for e in range(lo, hi):
                        w = v[e]
                        if rule == 1:
                            h = alpha_v * (ci * c[e] + si * s[e]) - w
                        elif rule == 2:
                            h = alpha_v * A - w
                        else:
                            h = rho * A * (v_max - w) - (w - v_min)
                        v[e] = max(w + b_k * h - b_p * (w - vr[e]), v_min)
                        vr[e] += r * (w - vr[e])
                        off[e] = min(int(d[e] / v[e] / dt + 0.5), buf_len - 1)
            for i in range(n):
                theta[i] += dt * dth[i]
                if amp > 0:
                    theta[i] += amp * np.random.normal()
            t += 1
        KP[p] = K; VP[p] = v
    return out, K, v, Kr, vr, KP, VP


def run(G, theta0, omega, K, v, F, D, rule, durations, seed, eps_s, lK, lv, g=0.0, gv=0.0, slow=True, tau=np.inf, Kr=None, vr=None, phi=None, alpha_v=1.0):
    F = np.atleast_2d(np.asarray(F, float)); m = len(durations)
    phi = np.zeros_like(F) if phi is None else np.asarray(phi, float)
    f = lambda x, t: np.broadcast_to(np.asarray(x, t), (m,)).copy()
    v_min = FLOOR[rule]
    buf = int(np.ceil(G.d.max() / min(v_min, v.min()) / DT)) + 3
    steps = np.array([int(round(x / DT)) for x in durations], dtype=np.int64)
    return _run(theta0, omega, G.ptr, G.src.astype(np.int64), G.d, G.norm, K, v, K if Kr is None else Kr, v if vr is None else vr, F, phi, 1.0, float(D),
                CODE[rule], f(lK, np.bool_), f(lv, np.bool_), f(g, float), f(gv, float), f(slow, float), 0.0 if np.isinf(tau) else 1 / tau, steps,
                DT, eps_s, ALPHA_S, EPS_V, alpha_v, RHO, V_MAX, v_min, buf, REC, seed)


def check():
    import time
    import sparse_model as S
    n = 100
    G = Graph(~np.eye(n, dtype=bool), ring(n), n)
    r = np.random.default_rng(1)
    om, th, F = r.normal(1, .01, n), r.uniform(0, 2 * np.pi, n), np.zeros(n)
    F[r.permutation(n)[:30]] = 2.0
    F = np.stack([F, 0 * F]); ne = len(G.d)
    for rule in CODE:
        for learn in (True, False):
            K0, v0 = np.zeros(ne), np.full(ne, V_INIT)
            t0 = time.time(); a, K1, v1 = S.run(G, th, om, K0, v0, F, .2, rule, [True, learn], [60, 40], 3, .02)
            t1 = time.time(); b, K2, v2, *_ = run(G, th, om, K0, v0, F, .2, rule, [60, 40], 3, .02, [True, learn], [True, learn])
            print(f"{rule:9s} max |dK| {np.abs(K1 - K2).max():.1e} |dv| {np.abs(v1 - v2).max():.1e} |dtheta| {np.abs(a - b).max():.1e}   {t1 - t0:.2f} s, {time.time() - t1:.2f} s")
    # weights alone against the exact solution: K = 0, no noise, no drive, all oscillators identical and in phase, zero distance -> cos = 1
    G0 = Graph(~np.eye(3, dtype=bool), np.zeros((3, 3)), 3)
    *_, K, v, Kr, vr, _, _ = run(G0, np.zeros(3), np.ones(3), np.zeros(6), np.full(6, .14), np.zeros(3), 0, "fixed", [300], 0, .02, True, False, g=4., tau=300.)
    M = np.array([[-.1, .08], [1 / 300, -1 / 300]]); b = np.array([.02, 0]); w, V = np.linalg.eig(M); x = -np.linalg.solve(M, b)
    ex = x + (V @ np.diag(np.exp(300 * w)) @ np.linalg.inv(V)) @ (-x)
    print("reference dynamics K, K_ref:", K[0], Kr[0], " exact:", ex)


if __name__ == "__main__" and sys.argv[1:] == ["check"]:
    check()
