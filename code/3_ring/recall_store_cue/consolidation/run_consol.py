"""
Recall without the hard freeze. python run_consol.py EXPERIMENT [N_NET]  -> raw/EXPERIMENT.npz        (experiments: EXPS below)

Protocol, seeds, stored and cued cells as ../run_recall.py: STORE 300, REST 60 (scrambled phases, no drive), CUE 80; noise 0.2 in storage, 0.10 after.
A run is described by (mode, speeds, tau, g, rest):
  mode    frozen   K fixed after storage (the old baseline)          plastic  K keeps learning, no reference (the known failure)
          always   K_ref starts at 0 and the same equations run all the time, storage included; nothing marks the end of storage
          tagged   storage as in the old runs, then K_ref := K once ("consolidate now"); afterwards K and K_ref both keep changing
          always-frozen   stored as in always, then frozen (diagnostic)
  rigid    as tagged but K_ref never changes (tau = infinity): the limit of a perfectly stable reference
  speeds  what v does after storage: frozen, plastic, or consol (own slow reference with the same g and tau, treated as K in that mode)
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
import time
from multiprocessing import Pool

import numpy as np

from consol_model import DT, HERE, REC, V_INIT, Graph, ring, run

sys.path.insert(0, os.path.join(HERE, "..", "..", "small_world"))
from sw_model import graph as ws_graph   # noqa: E402

OUT = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "results", "3_ring", "recall_store_cue", "consolidation"))   # results folder of this repository
N, M, Q, F0, D_STORE, EPS, T_STORE, T_CUE = 100, 30, 10, 2.0, 0.2, 0.02, 300, 80
CONDS = {"fixed": ("fixed", V_INIT), "fixed_fast": ("fixed", 0.5), "pairwise": ("pairwise", V_INIT), "glial": ("glial", V_INIT), "updown": ("updown", V_INIT)}
RULES3 = ("pairwise", "glial", "updown")
BASE = [("frozen", "frozen", 0, 0), ("plastic", "frozen", 0, 0), ("plastic", "plastic", 0, 0)]
TAUS = (30, 100, 300, 1000, 3000, 10000)
grid = lambda modes, sp, taus, gs, rests=(60,): [(m, s, t, g, r) for m in modes for s in sp for t in taus for g in gs for r in rests]
base = lambda rests=(60,): [(*b, r) for b in BASE for r in rests]
# name: (graph, conditions, noise at recall, repeats per network, run list)
EXPS = {
    # pull strength g and slow timescale tau, reference written at the end of storage
    "tagged": ("full", ("fixed",) + RULES3, 0.10, 1, base() + grid(("tagged",), ("consol",), (30, 100, 300, 1000), (1, 4, 16)) + grid(("rigid",), ("consol",), (0,), (1, 4, 16))
               + grid(("tagged",), ("frozen", "plastic"), (1000,), (4, 16))),
    # the same equations all the time, nothing marks the end of storage
    "always": ("full", RULES3, 0.10, 1, grid(("always",), ("consol",), (30, 100, 300, 1000), (1, 4))),
    # ... with five times longer storage (1500)
    "always_long": ("full", RULES3, 0.10, 1, grid(("always",), ("consol",), (30, 100, 300), (4,), (60, 300)) + [("plastic", "plastic", 0, 0, 60), ("frozen", "frozen", 0, 0, 60)]),
    # is the memory written badly or lost afterwards? stored as in always_long, then frozen
    "always_frozen": ("full", RULES3, 0.10, 1, grid(("always-frozen",), ("consol",), (30, 100, 300), (4,))),
    # longer rest between storage and cue
    "rest": ("full", RULES3, 0.10, 1, base((300,))[:1] + base((300,))[2:] + grid(("tagged",), ("consol",), (30, 100, 300, 1000), (4,), (300, 1000)) + grid(("tagged",), ("consol",), (300,), (16,), (1000,))),
    "sw_random": ("k10_p1", ("fixed",) + RULES3, 0.10, 2, base() + grid(("tagged",), ("consol",), (30, 100, 300, 1000), (1, 4, 16)) + grid(("always",), ("consol",), (100,), (4,))),
    "sw_local": ("k10_p0", ("fixed",) + RULES3, 0.10, 2, base() + grid(("tagged",), ("consol",), (30, 100, 300, 1000), (1, 4, 16)) + grid(("always",), ("consol",), (100,), (4,))),
    "pilot": ("full", ("pairwise",), 0.10, 1, base() + grid(("always", "tagged"), ("consol",), TAUS, (1, 4, 16))),
}


def make_graph(name, net):
    if name == "full":
        return Graph(~np.eye(N, dtype=bool), ring(N), N)
    k, p = {"k10_p1": (10, 1.0), "k10_p0": (10, 0.0), "k10_p0.1": (10, 0.1)}[name]
    return Graph(ws_graph(k, p, 7000 + net)[0], ring(N), k)


def store(G, cond, net, g=0.0, gv=0.0, tau=np.inf, T_store=T_STORE):
    rule, v0 = CONDS[cond]
    r = np.random.default_rng(7000 + net)
    om, perm, th = r.normal(1.0, 0.01, N), r.permutation(N), r.uniform(0, 2 * np.pi, N)
    F = np.zeros((1, N)); F[0, perm[:M]] = F0; ne = len(G.d)
    _, K, v, Kr, vr, _, _ = run(G, th, om, np.zeros(ne), np.full(ne, v0), F, D_STORE, rule, [T_store], net, EPS, True, True, g, gv, True, tau)
    return om, perm, K, v, Kr, vr


def recall(G, cond, S, spec, D, net, rep, cued):
    om, perm, K, v, Kr, vr = S
    mode, sp, tau, g, rest = spec
    F = np.zeros((2, N)); F[1, cued] = F0
    on = mode in ("always", "tagged", "rigid")
    gk = g if on else 0.0; gv = g if on and sp == "consol" else 0.0
    if mode in ("tagged", "rigid"):
        Kr, vr = K, v
    r = np.random.default_rng(90000 + net + 1000 * rep)
    o, _, _, Kr2, _, KP, VP = run(G, r.uniform(0, 2 * np.pi, N), om, K, v, F, D, CONDS[cond][0], [rest, T_CUE], 500 + net + 1000 * rep, EPS,
                                  "frozen" not in mode, "frozen" not in mode and sp != "frozen", gk, gv, True, tau if mode in ("always", "tagged") else np.inf, Kr, vr)
    t = np.arange(len(o)) * REC * DT
    z = np.exp(1j * (o - t[:, None]))[t >= rest + T_CUE - 40]             # last 40 units of the cue, phase relative to the cue
    return z, KP, VP, Kr2


def job(a):
    gname, cond, net, D, reps, specs, Ts = a
    G = make_graph(gname, net)
    st, res = {}, {}
    old = store(G, cond, net, T_store=Ts)
    perm = old[1]; ins = np.isin(np.arange(N), perm[:M]); AA = ins[G.dst] & ins[G.src]
    for spec in specs:
        mode, sp, tau, g, rest = spec
        key = (g, g if sp == "consol" else 0.0, tau) if mode.startswith("always") else 0
        if key not in st:
            st[key] = store(G, cond, net, *key, T_store=Ts) if key else old
        S = st[key]; z, x = [], []
        for q in range(reps):
            zz, KP, VP, Kr = recall(G, cond, S, spec, D, net, q, perm[:Q])
            z.append([zz[:, perm[Q:M]].mean(), zz[:, perm[M:]].mean(), np.abs(zz[:, perm[Q:M]].mean(1)).mean()])
            c = lambda u: np.corrcoef(u, old[2])[0, 1]                    # similarity to the frozen stored pattern
            x.append([S[2][AA].mean(), KP[0][AA].mean(), KP[1][AA].mean(), c(S[2]), c(KP[0]), c(KP[1]), np.abs(KP[1][~AA]).mean(),
                      S[3][AA].mean(), VP[0][AA].mean(), VP[1][AA].mean(), np.sqrt(((KP[1] - KP[0]) ** 2).mean())])
        name = f"{gname}|{cond}|{D:g}|{mode}|{sp}|{tau:g}|{g:g}|{rest:g}"
        res["z|" + name] = np.array(z, np.complex64); res["x|" + name] = np.array(x, np.float32)
    return res


def job2(a):
    """Second memory: store A, rest 60, store B (30 other cells, 300 units), rest 60, cue A or B. g acts from the end of storage of A; tau = 1000.
    again = 1: K_ref := K once more after B."""
    cond, net = a
    G = make_graph("full", net)
    om, perm, K, v, _, _ = store(G, cond, net)
    A, B = perm[:M], perm[M:2 * M]
    res = {}
    for mode, g, again in (("frozen", 0, 0), ("plastic", 0, 0), ("tagged", 1, 0), ("tagged", 4, 0), ("tagged", 16, 0), ("tagged", 4, 1), ("tagged", 16, 1)):
        on = mode != "frozen"
        r = np.random.default_rng(60000 + net)
        F = np.zeros((2, N)); F[1, B] = F0
        o, K1, v1, Kr, vr, KP, _ = run(G, r.uniform(0, 2 * np.pi, N), om, K, v, F, D_STORE, CONDS[cond][0], [60, T_STORE], 60000 + net, EPS, on, on, g, g, True, 1000., K, v)
        S = (om, perm, K1, v1, K1 if again else Kr, v1 if again else vr)
        for nm, X in (("A", A), ("B", B)):
            # mode "always" here only means: go on with the K_ref handed over
            zz, *_ = recall(G, cond, S, ("always" if on else "frozen", "consol" if on else "frozen", 1000., g, 60), 0.10, net, 0, X[:Q])
            res[f"z|{cond}|{mode}|{g}|{again}|cue{nm}"] = np.array([[zz[:, A[Q:]].mean(), zz[:, B[Q:]].mean(), zz[:, perm[2 * M:]].mean()]], np.complex64)
    return res


def job0(a):
    """Control: "storage" without any drive, then the usual cue. What alignment do learning networks reach that never stored the group?"""
    gname, cond, net = a
    global F0
    keep, F0 = F0, 0.0
    G = make_graph(gname, net); S = store(G, cond, net)
    F0 = keep; p = S[1]; res = {}
    for mode, sp in (("frozen", "frozen"), ("plastic", "plastic")):
        zz, *_ = recall(G, cond, S, (mode, sp, 0, 0, 60), 0.10, net, 0, p[:Q])
        res[f"z|{gname}|{cond}|{mode}"] = np.array([[zz[:, p[Q:M]].mean(), zz[:, p[M:]].mean(), 0]], np.complex64)
    return res


def job3(a):
    """Second memory with a gate: the pull is off while B is stored, then K_ref moves halfway to K (K_ref := (K_ref + K) / 2) and the pull is back."""
    cond, net = a
    G = make_graph("full", net); om, perm, K, v, _, _ = store(G, cond, net)
    A, B = perm[:M], perm[M:2 * M]; res = {}
    for g in (4, 16):
        r = np.random.default_rng(60000 + net)
        F = np.zeros((2, N)); F[1, B] = F0
        gate = [g, 0]
        _, K1, v1, Kr, vr, _, _ = run(G, r.uniform(0, 2 * np.pi, N), om, K, v, F, D_STORE, CONDS[cond][0], [60, T_STORE], 60000 + net, EPS, True, True, gate, gate, True, 1000., K, v)
        S = (om, perm, K1, v1, (Kr + K1) / 2, (vr + v1) / 2)
        for nm, X in (("A", A), ("B", B)):
            zz, *_ = recall(G, cond, S, ("always", "consol", 1000., g, 60), 0.10, net, 0, X[:Q])
            res[f"z|{cond}|gated|{g}|half|cue{nm}"] = np.array([[zz[:, A[Q:]].mean(), zz[:, B[Q:]].mean(), 0]], np.complex64)
    return res


def go(name, n_net):
    if name == "second":
        return pool(job2, [(c, n) for n in range(n_net) for c in RULES3], name)
    if name == "second_gated":
        return pool(job3, [(c, n) for n in range(n_net) for c in RULES3], name)
    if name == "nostore":
        return pool(job0, [(g, c, n) for g in ("full", "k10_p1", "k10_p0") for n in range(n_net) for c in RULES3], name)
    gname, conds, D, reps, specs = EXPS[name]
    jobs = [(gname, c, n, D, reps, specs, 1500 if name in ('always_long', 'always_frozen') else T_STORE) for n in range(n_net) for c in conds]
    pool(job, jobs, name)


def pool(job, jobs, name):
    t0, acc = time.time(), {}
    with Pool(int(os.environ.get("PROCS", "4"))) as p:
        for r in p.imap(job, jobs):
            for k, x in r.items():
                acc.setdefault(k, []).append(x)
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "raw", name + ".npz"), **{k: np.array(x) for k, x in acc.items()})
    print(name, "done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    go(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 32)
