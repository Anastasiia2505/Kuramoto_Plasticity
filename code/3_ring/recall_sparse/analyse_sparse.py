"""Statistics of the small-world recall runs, bootstrap over networks (paired between rules and graphs). -> summary_small_world.json"""
import json
import os
import sys

import numpy as np

from run_sparse import CONDS, D_RECALL, GRAPHS, OUT, M, Q

B = 4000
Z = {}
for g in GRAPHS:
    f = os.path.join(OUT, "raw", f"sw_{g}.npz")
    if os.path.exists(f):
        Z.update({k: x for k, x in np.load(f).items()})
GR = [g for g in GRAPHS if f"perm|{g}|updown" in Z]


def idx(n):
    return np.random.default_rng(0).integers(0, n, (B, n))


def ci(x):
    x = np.asarray(x, float)
    b = np.nanmean(x[idx(len(x))], 1)
    return [round(float(q), 3) for q in (np.nanmean(x), *np.percentile(b, [2.5, 97.5]))]


def group(g, c, var="learned", kind="cue", D=0.1, which="unc"):
    """phasor of the group relative to the cue, shape (networks, repeats)"""
    p = Z[f"perm|{g}|{c}"]; p = p[:, Q:M] if which == "unc" else p[:, M:]
    z = Z[f"z|{g}|{c}|{var}|{kind}|{D:g}"]
    return np.take_along_axis(z, p[:, None], 2).mean(2)


def locking(z):
    """|E z| over repeats, bias removed: mean over networks of (|sum z|^2 - sum |z|^2) / (n (n - 1)); returned per network, squared"""
    n = z.shape[1]
    return (np.abs(z.sum(1)) ** 2 - (np.abs(z) ** 2).sum(1)) / (n * (n - 1))


def root(x):
    b = x[idx(len(x))].mean(1)
    s = lambda q: float(np.sign(q) * np.sqrt(abs(q)))
    return [round(s(q), 3) for q in (x.mean(), *np.percentile(b, [2.5, 97.5]))]


def cell_leak(g, c, var="learned", kind="cue", D=0.1, which="non"):
    """locking of single oscillators to the cue at any fixed phase, bias removed, mean over the set; per network, squared"""
    p = Z[f"perm|{g}|{c}"]; p = p[:, Q:M] if which == "unc" else p[:, M:]
    return locking(np.take_along_axis(Z[f"z|{g}|{c}|{var}|{kind}|{D:g}"], p[:, None], 2)).mean(1)


def lag(z):
    """phase of the uncued group relative to the cue; negative = behind"""
    n = z.mean(1); a = np.angle(n.sum())
    b = np.angle(n[idx(len(n))].sum(1) * np.exp(-1j * a))
    return [round(float(q), 3) for q in (a, *(a + np.percentile(b, [2.5, 97.5])))]


def align(*a, **k):
    return group(*a, **k).real.mean(1)


if __name__ == "__main__":
    out = {}
    for g in GR:
        for c in CONDS:
            for var in ("learned", "v_reset", "v_shuffled", "untrained"):
                for D in D_RECALL:
                    if f"z|{g}|{c}|{var}|cue|{D:g}" not in Z:
                        continue
                    z = group(g, c, var, D=D); u = group(g, c, var, D=D, which="non")
                    r = dict(align=ci(z.real.mean(1)), locking=root(locking(z)), lag=lag(z), leak=ci(u.real.mean(1)), leak_locking=root(locking(u)), leak_cell=root(cell_leak(g, c, var, D=D)), cell=root(cell_leak(g, c, var, D=D, which="unc")))
                    R = Z[f"R|{g}|{c}|{var}|cue|{D:g}"].mean(1)
                    r.update(R_cue=ci(R[:, 0]))
                    if var == "learned":
                        n = Z[f"R|{g}|{c}|{var}|none|{D:g}"].mean(1)
                        r.update(R_none=ci(n[:, 0]), gain=ci(R[:, 0] - n[:, 0]), align_none=ci(align(g, c, kind="none", D=D)))
                    out[f"{g}|{c}|{var}|{D:g}"] = r
            kv = np.nanmean(Z[f"kv|{g}|{c}"], 0)
            out[f"kv|{g}|{c}"] = dict(zip(("K_AA", "absK_AA", "v_AA", "v_AA_long", "v_AA_short", "d_AA", "pull", "absK_rest", "v_sd_AA"), kv.round(3).tolist()))
    for D in D_RECALL:
        for g in GR:
            A = {c: align(g, c, D=D) for c in CONDS}
            for a, b in (("pairwise", "fixed"), ("pairwise", "fixed_fast"), ("pairwise", "glial"), ("pairwise", "glial_s"), ("pairwise", "updown"), ("glial_s", "fixed"), ("updown", "fixed"), ("glial", "fixed"), ("glial_s", "updown")):
                e = dict(diff=ci(A[a] - A[b]))
                if "full" in GR and g != "full":     # interaction: is the difference larger than all-to-all, same networks
                    e["minus_full"] = ci((A[a] - A[b]) - (align("full", a, D=D) - align("full", b, D=D)))
                out[f"diff|{g}|{a}-{b}|{D:g}"] = e
            for w in ("v_reset", "v_shuffled"):
                out[f"diff|{g}|pairwise-{w}|{D:g}"] = dict(diff=ci(A["pairwise"] - align(g, "pairwise", w, D=D)))
            P = ["pairwise", "glial_s", "updown"]
            sd = lambda ix: np.std([A[c][ix].mean() for c in P])
            out[f"spread|{g}|{D:g}"] = round(float(np.std([A[c].mean() for c in P])), 3)
            if "full" in GR and g != "full":
                out[f"fixed_vs_full|{g}|{D:g}"] = {c: ci(A[c] - align("full", c, D=D)) for c in CONDS}
    json.dump(out, open(os.path.join(OUT, "summary_small_world.json"), "w"), indent=1)
    for D in D_RECALL:
        print(f"\nD={D}  align / locking / lag / leak / R_none")
        for g in GR:
            for k, r in out.items():
                if k.startswith(g + "|") and k.endswith(f"|{D:g}"):
                    print(f"{k:34s} {r['align']} L{r['locking'][0]:.2f} lag {r['lag']} leak {r['leak'][0]:.2f} group {r['leak_locking'][0]:.2f} cell {r['leak_cell']} R0 {r.get('R_none', [None])[0]}")
    for k, r in out.items():
        if k[:2] in ("kv", "di", "sp", "fi"):
            print(k, r)
