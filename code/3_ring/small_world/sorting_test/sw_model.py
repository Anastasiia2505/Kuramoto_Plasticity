r"""
Small-world (Watts-Strogatz) version of the ring model of ../figure8_*: same constants, seeds, classifier and
delay buffer (written before it is read), but coupling and plasticity exist only on the edges of a graph A.

    dtheta_i/dt = omega_i + (1/k) sum_j A_ij K_ij sin(theta_j(t - tau_ij) - theta_i(t)),   tau_ij = d_ij / v_ij
    dK_ij/dt    = eps_s (alpha_s cos(theta_i(t) - theta_j(t - tau_ij)) - K_ij)
    pairwise    dv_ij/dt = eps_v (alpha_v cos(theta_i(t) - theta_j(t - tau_ij)) - v_ij),            v_ij >= 0.1
    glial       dv_ij/dt = eps_v (alpha_v A_i - v_ij),                                              v_ij >= 0.1
    updown      dv_ij/dt = rho eps_v A_i (v_max - v_ij) - eps_v (v_ij - v_min),       v_min = 0.02, v_max = 1
    A_i = |(1/k) sum_j A_ij K_ij exp(i theta_j(t - tau_ij))|     (i is the receiving oscillator)

k is the mean degree. Edge lengths d_ij:
    variant G  ring distance between the two ends, also for shortcuts (a shortcut is a long, slow axon)
    variant T  a rewired edge keeps the length of the lattice edge it replaced (topology changes, delays do not)
"""
import numpy as np
from numba import njit

from topology import ring_dist, watts_strogatz

N, L = 100, 1.0
OMEGA_MEAN, OMEGA_STD = 1.0, 0.01
DT, T_STEPS, WINDOW = 0.01, 19000, 100
EPS_S, ALPHA_S, V_INIT = 0.1, 1.0, 0.14
BASE_SEED = 5000
RULES = {"pairwise": 0, "glial": 1, "updown": 2}
V_LIMITS = {"pairwise": (0.1, 1e4), "glial": (0.1, 1e4), "updown": (0.02, 1.0)}
M_CANDIDATES = (0, 0.5, 1, 1.5, 2)
ERRATIC_THRESHOLD = 0.3
RING = ring_dist(N, L)
STEPS = np.rint(RING * N / L).astype(int)


@njit(cache=True, fastmath=True)
def _run(theta0, omega, ptr, nbr, d, norm, rule, x, eps_v, t_steps, window, dt, eps_s, alpha_s,
         v_init, v_min, v_max, buf_len, freq_steps, perm, sig_mode, t_sw, sw_mode):
    n, ne = theta0.shape[0], nbr.shape[0]
    K, v = np.full(ne, alpha_s), np.full(ne, v_init)
    Ksum, vsum = np.zeros(ne), np.zeros(ne)
    buf = np.empty((n, buf_len, 2))                          # cos and sin of the past phases of each oscillator
    for k in range(buf_len):                                 # free-running history
        for i in range(n):
            ph = theta0[i] + omega[i] * (k - buf_len + 1) * dt
            buf[i, k, 0], buf[i, k, 1] = np.cos(ph), np.sin(ph)
    theta, dtheta = theta0.copy(), np.empty(n)
    past = theta0.copy()
    sig = np.zeros(ne)
    out = np.empty((window, n))
    for t in range(t_steps):
        if t == t_steps - freq_steps:
            past[:] = theta
        if t == t_sw:
            if sw_mode >= 1:
                eps_v = 0.0
            if sw_mode == 2:
                v = v[perm]
        slot = t % buf_len
        for i in range(n):                                   # write first: zero delay reads theta(t)
            buf[i, slot, 0], buf[i, slot, 1] = np.cos(theta[i]), np.sin(theta[i])
        for i in range(n):
            ci, si = buf[i, slot, 0], buf[i, slot, 1]
            acc = zr = zi = 0.0
            for e in range(ptr[i], ptr[i + 1]):
                k0 = min(int(d[e] / v[e] / dt + 0.5), buf_len - 1)
                row = slot - k0 if slot >= k0 else slot - k0 + buf_len
                cj, sj = buf[nbr[e], row, 0], buf[nbr[e], row, 1]
                cos_diff = ci * cj + si * sj
                acc -= K[e] * (si * cj - ci * sj)
                zr += K[e] * cj
                zi += K[e] * sj
                K[e] += dt * eps_s * (alpha_s * cos_diff - K[e])
                sig[e] = cos_diff
            if rule == 0 and eps_v != 0.0:
                m = 0.0
                for e in range(ptr[i], ptr[i + 1]):
                    m += sig[e]
                m /= max(ptr[i + 1] - ptr[i], 1)
                for e in range(ptr[i], ptr[i + 1]):
                    q = sig[e] if sig_mode == 0 else sig[perm[e]] if sig_mode == 1 else m if sig_mode == 2 else abs(sig[e])
                    v[e] = max(v[e] + dt * eps_v * (x * q - v[e]), v_min)
            dtheta[i] = omega[i] + acc / norm
            if rule != 0 and eps_v != 0.0:
                a = np.sqrt(zr * zr + zi * zi) / norm
                for e in range(ptr[i], ptr[i + 1]):
                    if rule == 1:
                        dv = eps_v * (x * a - v[e])
                    else:
                        dv = x * eps_v * a * (v_max - v[e]) - eps_v * (v[e] - v_min)
                    v[e] = min(max(v[e] + dt * dv, v_min), v_max)
        for i in range(n):
            theta[i] += dt * dtheta[i]
        if t >= t_steps - window:
            out[t - (t_steps - window)] = theta
            Ksum += K
            vsum += v
    return out, Ksum / window, vsum / window, (theta - past) / (freq_steps * dt)


def connected(A):
    seen, front = {0}, [0]
    while front:
        front = [int(w) for u in front for w in np.flatnonzero(A[u]) if w not in seen and not seen.add(w)]
    return len(seen) == len(A)


def graph(k, p, seed):
    """Adjacency from topology.py plus the edge lengths of variant T. The graph has its own random stream, so changing
    p, the rule or the variant never changes omega or theta(0). Redrawn until connected."""
    if k == N - 1:
        return np.ones((N, N), np.uint8) - np.eye(N, dtype=np.uint8), RING.copy()
    for attempt in range(100):
        A = watts_strogatz(N, k, p, np.random.default_rng([seed, 1, attempt]))
        if connected(A):
            break
    else:
        raise RuntimeError("no connected graph")
    # replay the same random draws, moving the length along with each edge
    rng, B, D = np.random.default_rng([seed, 1, attempt]), np.zeros((N, N), np.uint8), np.zeros((N, N))
    B[(STEPS > 0) & (STEPS <= k // 2)] = 1
    D[B > 0] = RING[B > 0]
    for s in range(1, k // 2 + 1):
        for i in range(N):
            j = (i + s) % N
            if B[i, j] and rng.random() < p:
                free = np.flatnonzero((B[i] == 0) & (np.arange(N) != i))
                if free.size == 0:
                    continue
                new = rng.choice(free)
                D[i, new] = D[new, i] = D[i, j]
                D[i, j] = D[j, i] = 0
                B[i, j] = B[j, i] = 0
                B[i, new] = B[new, i] = 1
    assert (A == B).all()
    return A, D


def simulate(rule, variant, k, p, x, eps_v, seed, t_steps=T_STEPS, dt=DT, norm=None, eps_s=EPS_S, sig_mode=0, t_sw=-1, sw_mode=0):
    """x is alpha_v (pairwise, glial) or rho = eps_up / eps_down (updown).
    eps_s = 0 keeps every coupling at 1. Returns last-window phases, edge arrays (src, dst, d, K, v) and mean frequencies over the last 20 time units."""
    rng = np.random.default_rng(seed)
    omega = rng.normal(OMEGA_MEAN, OMEGA_STD, N)
    theta0 = rng.uniform(0, 2 * np.pi, N)
    A, DT_len = graph(k, p, seed)
    src, dst = np.nonzero(A)
    ptr = np.concatenate(([0], np.cumsum(A.sum(1).astype(np.int64))))
    d = (RING if variant == "G" else DT_len)[src, dst]
    v_min, v_max = V_LIMITS[rule]
    buf_len = int(np.ceil(d.max() / v_min / dt)) + 3
    # each edge is matched to another edge of the same receiver (random cyclic order: never itself)
    prng, perm = np.random.default_rng([seed, 7]), np.arange(len(dst))
    for i in range(N):
        o = prng.permutation(np.arange(ptr[i], ptr[i + 1])); perm[o] = np.roll(o, 1)
    win, K, v, freq = _run(theta0, omega, ptr, dst.astype(np.int64), d, float(norm or k), RULES[rule], float(x),
                           float(eps_v), t_steps, WINDOW, dt, eps_s, ALPHA_S, V_INIT, v_min, v_max, buf_len,
                           int(round(20 / dt)), perm, sig_mode, t_sw, sw_mode)
    return win, dict(src=src, dst=dst, d=d, K=K, v=v), freq


def scores(win, modes=M_CANDIDATES):
    j, out, z = np.arange(N), {}, np.exp(1j * win)
    for m in modes:
        for sign in ((1,) if m == 0 else (1, -1)):
            wave = np.exp(1j * sign * 2 * np.pi * m * j / N)
            z1, zp = z @ wave / N, (z * z) @ wave ** 2 / N
            out[f"{m}|{sign}"] = (float(np.abs(z1).mean()), float(np.abs(np.abs(zp) - np.abs(z1)).mean()))
    return out


def classify(sc):
    """Label {m,s} or {m,d} from the largest r1 or r2 = |r' - r1|; same rule as the Figure 7-10 scripts."""
    best, lab = -1.0, None
    for key, (r1, r2) in sc.items():
        m = key.split("|")[0]
        if r1 > best:
            best, lab = r1, f"{m},s"
        if r2 > best:
            best, lab = r2, f"{m},d"
    return ("erratic" if best < ERRATIC_THRESHOLD else lab), best


def offsets(win):
    """Phase of every oscillator relative to oscillator 1, averaged over the window."""
    return np.angle(np.mean(np.exp(1j * (win - win[:, :1])), axis=0))


def measure(win, E, freq, k):
    sc = scores(win)
    lab, best = classify(sc)
    wide = classify(scores(win, [m / 2 for m in range(0, 21)]))         # same rule, m up to 10
    z = np.exp(1j * win)
    adj = np.zeros((N, N))
    adj[E["src"], E["dst"]] = 1
    zm = z @ adj.T
    deg = np.bincount(E["src"], minlength=N)
    D = (z.T @ z.conj()).real / WINDOW
    De, short = D[E["src"], E["dst"]], STEPS[E["src"], E["dst"]] > k // 2
    ph = offsets(win)
    step = np.angle(np.exp(1j * (np.roll(ph, -1) - ph)))
    r = dict(label=lab, best=round(best, 4), label_wide=wide[0], best_wide=round(wide[1], 4),
             R=round(sc["0|1"][0], 4), R2=round(float(np.abs((z * z).mean(1)).mean()), 4),
             R_local=round(float((np.abs(zm) / deg).mean()), 4), winding=int(round(step.sum() / (2 * np.pi))),
             freq=round(float(freq.mean()), 4), freq_sd=round(float(freq.std()), 5),
             n_short=int(short.sum()), corr_KD=round(float(np.corrcoef(E["K"], De)[0, 1]), 4) if E["K"].std() > 0 else None,
             dphi=[round(float(q), 3) for q in ph])
    for name, sel in (("lat", ~short), ("sc", short)):
        if sel.any():
            K, v = E["K"][sel], E["v"][sel]
            r.update({f"K_{name}": round(float(K.mean()), 4), f"Kabs_{name}": round(float(np.abs(K).mean()), 4),
                      f"Kneg_{name}": round(float((K < 0).mean()), 4), f"v_{name}": round(float(v.mean()), 4),
                      f"tau_{name}": round(float((E["d"][sel] / v).mean()), 4), f"D_{name}": round(float(De[sel].mean()), 4)})
    return r
