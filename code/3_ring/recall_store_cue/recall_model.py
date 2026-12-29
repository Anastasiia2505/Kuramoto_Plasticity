r"""
Store-and-cue (recall) experiment on the all-to-all Kuramoto ring with plastic coupling and plastic conduction speed.

    dtheta_i = [omega_i - (1/N) sum_j K_ij sin(theta_i(t) - theta_j(t - tau_ij)) + F_i sin(Omega t + phi_i - theta_i)] dt
               + sqrt(2 D) dW_i ,                tau_ij = d_ij / v_ij
    dK_ij/dt = eps_s (alpha_s cos(theta_i(t) - theta_j(t - tau_ij)) - K_ij)

Speed rules (all as used before in this project; A_i = |(1/N) sum_j K_ij exp(i theta_j(t - tau_ij))|)
    fixed     v = v0, not plastic
    pairwise  dv_ij/dt = eps_v (alpha_v cos(theta_i - theta_j') - v_ij)              per axon, signed
    glial     dv_ij/dt = eps_v (alpha_v A_i - v_ij)                                  per receiving neuron
    updown    dv_ij/dt = eps_v (rho A_i (v_max - v_ij) - (v_ij - v_min))             per receiving neuron

The two additions to the ../figure_glial_perconn kernel are the drive F and the phase noise D.
With F = D = 0 the kernel reproduces that kernel (`python recall_model.py check`).
"""
import os
import sys

import numpy as np
from numba import njit

N, L, DT = 100, 1.0, 0.01
OMEGA_MEAN, OMEGA_STD = 1.0, 0.01
EPS_S, ALPHA_S, EPS_V, ALPHA_V, V_INIT = 0.1, 1.0, 0.05, 1.0, 0.14
RHO, V_MAX = 4.0, 1.0
CODE = {"fixed": 0, "pairwise": 1, "glial": 2, "updown": 3}
FLOOR = {"fixed": 0.1, "pairwise": 0.1, "glial": 0.1, "updown": 0.02}
REC = 20                                          # phases are saved every REC steps


@njit(cache=True, fastmath=True)
def _run(theta0, omega, d, K, v, F, phi, Omega, D, rule, plastic, steps, dt, eps_s, alpha_s, eps_v,
         alpha_v, rho, v_max, v_min, buf_len, rec, seed):
    """F has shape (n_phases, n); phi is the phase of the drive; phase p lasts steps[p] steps; plastic[p] switches learning of K and v."""
    np.random.seed(seed)
    n = theta0.shape[0]
    K, v = K.copy(), v.copy()
    fc = np.empty(buf_len * n)                    # cos and sin of past phases
    fs = np.empty(buf_len * n)
    for k in range(buf_len):                      # free-running history
        for i in range(n):
            ph = theta0[i] + omega[i] * (k - buf_len + 1) * dt
            fc[k * n + i] = np.cos(ph)
            fs[k * n + i] = np.sin(ph)
    theta = theta0.copy()
    out = np.empty((steps.sum() // rec, n))
    dth = np.empty(n)
    C = np.empty(n); cd = np.empty(n); sd = np.empty(n)
    off = np.empty((n, n), dtype=np.int32)
    for i in range(n):
        for j in range(n):
            off[i, j] = min(np.int32(d[i, j] / v[i, j] / dt + 0.5), buf_len - 1)
    amp = np.sqrt(2 * D * dt)
    t = 0
    for p in range(steps.shape[0]):
        learn = plastic[p]
        for _ in range(steps[p]):
            slot = t % buf_len
            if t % rec == 0:
                out[t // rec] = theta
            for i in range(n):                    # write first: zero delay reads theta(t)
                fc[slot * n + i] = np.cos(theta[i])
                fs[slot * n + i] = np.sin(theta[i])
            for i in range(n):
                ci = fc[slot * n + i]
                si = fs[slot * n + i]
                for j in range(n):
                    row = slot - off[i, j]
                    row = row + buf_len if row < 0 else row
                    cd[j] = fc[row * n + j]
                    sd[j] = fs[row * n + j]
                acc = zr = zi = 0.0
                for j in range(n):
                    k = K[i, j]
                    C[j] = ci * cd[j] + si * sd[j]
                    acc -= k * (si * cd[j] - ci * sd[j])
                    zr += k * cd[j]
                    zi += k * sd[j]
                dth[i] = omega[i] + acc / n + F[p, i] * np.sin(Omega * t * dt + phi[p, i] - theta[i])
                if learn:
                    for j in range(n):
                        K[i, j] += dt * eps_s * (alpha_s * C[j] - K[i, j])
                    K[i, i] = 0.0
                    if rule > 0:
                        A = np.sqrt(zr * zr + zi * zi) / n
                        for j in range(n):
                            if rule == 1:
                                g = alpha_v * C[j] - v[i, j]
                            elif rule == 2:
                                g = alpha_v * A - v[i, j]
                            else:
                                g = rho * A * (v_max - v[i, j]) - (v[i, j] - v_min)
                            v[i, j] = max(v[i, j] + dt * eps_v * g, v_min)
                            off[i, j] = min(np.int32(d[i, j] / v[i, j] / dt + 0.5), buf_len - 1)
            for i in range(n):
                theta[i] += dt * dth[i]
                if amp > 0:
                    theta[i] += amp * np.random.normal()
            t += 1
    return out, K, v


def ring():
    i = np.arange(N)
    raw = np.abs(i[:, None] - i[None, :]).astype(float)
    return (L / N) * np.minimum(raw, N - raw)


def run(theta0, omega, K, v, F, D, rule, plastic, durations, seed, eps_s=EPS_S, eps_v=EPS_V,
        alpha_v=ALPHA_V, rho=RHO, v_max=V_MAX, phi=None):
    d = ring()
    F = np.atleast_2d(np.asarray(F, float))
    phi = np.zeros_like(F) if phi is None else np.asarray(phi, float)
    v_min = FLOOR[rule]
    buf = int(np.ceil(d.max() / min(v_min, v.min()) / DT)) + 3
    steps = np.array([int(round(x / DT)) for x in durations], dtype=np.int64)
    return _run(theta0, omega, d, K, v, F, phi, OMEGA_MEAN, float(D), CODE[rule],
                np.array(plastic, dtype=np.bool_), steps, DT, eps_s, ALPHA_S, eps_v, alpha_v, rho, v_max,
                v_min, buf, REC, seed)


def check():
    sys.path.insert(0, os.environ.get("PERCONN", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figure_glial_perconn")))
    import Ring_glial_perconn as G
    rng = np.random.default_rng(5000)
    om, th = rng.normal(1, .01, N), rng.uniform(0, 2 * np.pi, N)
    K0 = ALPHA_S * (1 - np.eye(N)); v0 = np.full((N, N), V_INIT)
    d = ring()
    buf = int(np.ceil(d.max() / .1 / DT)) + 3
    for r in ("pairwise", "glial"):
        _, K1, v1 = G._run(th, om, d, 1.0, .05, G.RULES.index(r), 19000, 1, DT, .1, 1.0, V_INIT, .1, buf)
        _, K2, v2 = run(th, om, K0, v0, np.zeros(N), 0, r, [True], [190], 0)
        o = ~np.eye(N, dtype=bool)
        print(r, "largest difference in K, v:", np.abs(K1 - K2)[o].max(), np.abs(v1 - v2)[o].max())


if __name__ == "__main__" and sys.argv[1:] == ["check"]:
    check()
