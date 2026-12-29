"""Why is pairwise recall late on the lattice (k = 10, p = 0) although its stored-to-stored axons are fast? Swap parts of v (or cut K) at recall.
python lag_source.py -> summary_lag_source.json"""
import json, os, sys
import numpy as np
from run_sparse import *   # noqa: F401,F403
import run_sparse as S

def one(a):
    gname, net = a
    r = np.random.default_rng(7000 + net)
    om, perm, th = r.normal(1.0, 0.01, N), r.permutation(N), r.uniform(0, 2 * np.pi, N)
    g = make_graph(gname, net); F = np.zeros((1, N)); F[0, perm[:M]] = F0; ne = len(g.d)
    ins = np.isin(np.arange(N), perm[:M]); R, X = ins[g.dst], ins[g.src]
    parts = {"stored->stored": R & X, "unstored->stored": R & ~X, "stored->unstored": ~R & X, "unstored->unstored": ~R & ~X}
    out = {}
    W = {}
    for rule in ("pairwise", "updown"):
        _, K, v = run(g, th, om, np.zeros(ne), np.full(ne, V_INIT), F, D_STORE, rule, [True], [T_STORE], net, EPS_STORE)
        W[rule] = K, v
    def rec(name, K, v):
        z = np.concatenate([score(recall(g, "updown", om, K, v, perm[:Q], 0.05, net, q), [perm[Q:M]])[1][None] for q in range(2)])
        out[name] = [complex(z[:, perm[Q:M]].mean())]
    (K, v), (Ku, vu) = W["pairwise"], W["updown"]
    rec("pairwise", K, v); rec("updown", Ku, vu); rec("pairwise K, updown v", K, vu)
    for n, s in parts.items():
        w = v.copy(); w[s] = vu[s]; rec(f"pairwise, updown v on {n}", K, w)
    c = K.copy(); c[parts["unstored->stored"]] = 0; rec("pairwise, unstored->stored cut", c, v)
    c = Ku.copy(); c[parts["unstored->stored"]] = 0; rec("updown, unstored->stored cut", c, vu)
    s = parts["unstored->stored"]
    out["info"] = [float(K[s].mean()), float(Ku[s].mean()), float(v[s].mean()), float(vu[s].mean())]
    return out

if __name__ == "__main__":
    res = {}
    for gname in ("k10_p0",):
        with Pool(2) as p: r = p.map(one, [(gname, n) for n in range(24)])
        for k in r[0]:
            if k == "info": res[f"{gname}|K,Ku,v,vu unstored->stored"] = np.mean([x[k] for x in r], 0).round(3).tolist(); continue
            z = np.array([x[k][0] for x in r]); res[f"{gname}|{k}"] = dict(align=round(float(z.real.mean()), 3), lag=round(float(np.angle(z.sum())), 3))
    json.dump(res, open(os.path.join(S.OUT, "summary_lag_source.json"), "w"), indent=1)
    for k, x in res.items(): print(k, x)
