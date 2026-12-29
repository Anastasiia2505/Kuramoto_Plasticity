"""Bootstrap summary of the recall runs (over networks), intrinsic rhythm of each assembly, and the figures.
python analyse.py intrinsic   -> raw/intrinsic.npz (short extra runs)      python analyse.py   -> summary.json, figures/"""
import json
import os
import sys
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from recall_model import DT, N
from run_recall import CONDS, CUE_LATE, D_RECALL, OUT, M, N_NET, PHASES, Q, T, recall, store

COL = {"fixed": "#666666", "fixed_fast": "#b0b0b0", "pairwise": "#257de0", "glial": "#f47230", "updown": "#00b894"}
NAME = {"fixed": "No speed plasticity (v = 0.14)", "fixed_fast": "No speed plasticity (v = 0.5)",
        "pairwise": "Pairwise (per axon)", "glial": "Glial A_i (per neuron)", "updown": "Up/down (per neuron)"}
RES = os.path.join(OUT, "raw")
FIG = os.path.join(OUT, "figures")
RELEASE = T >= sum(PHASES[:2]) + 10


def intr(a):
    """one network and rule: phases at four moments (D = 0.10), and assembly frequency without any cue at D = 0.05"""
    cond, net = a
    om, p, K, v, o = store(cond, net)
    tm = np.arange(len(o)) * 0.2
    prof = [np.angle(np.exp(1j * (o - tm[:, None]))[-25:].mean(0))]
    ph = recall(cond, om, K, v, p[:Q], 0.10, net)
    for end in (60, 140, 180):
        s = int(end * 5)
        prof.append(np.angle(np.exp(1j * ph[s - 25:s]).mean(0)))
    ph = recall(cond, om, K, v, [], 0.05, net)
    z = np.unwrap(np.angle(np.exp(1j * ph[:, p[:M]]).mean(1)))
    freq = np.polyfit(T[T > 30], z[T > 30], 1)[0]
    # expected rate change of each member when all members are exactly in phase, from the delays alone
    i = np.arange(N); raw = np.abs(i[:, None] - i[None]); d = np.minimum(raw, N - raw) / N
    push = (-(K * np.sin(d / v))[np.ix_(p[:M], p[:M])].sum(1) / N)
    pull = ((K * np.cos(d / v))[np.ix_(p[:M], p[:M])].sum(1) / N)
    return np.array(prof), freq, push.mean(), push.std(), pull.mean(), p


def boot(x, n=4000):
    x = np.asarray(x, float)
    b = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(q), 3) for q in (x.mean(), *np.percentile(b, [2.5, 97.5]))]


def w(a, sel):
    return a[..., sel].mean(-1)


def summary():
    out = {}
    for mode in ("single", "cuesize", "plastic", "storefast", "pair"):
        z = np.load(os.path.join(RES, mode + ".npz"))
        for k in z:
            if not (k.startswith("curve") and "|cue|" in k):
                continue
            _, c, var, _, i = k.split("|")
            a, b = z[k], z[k.replace("|cue|", "|none|")]
            t = z[f"time|{c}|{var}|{i}"]
            r = dict(R_none=boot(w(b[:, 0, 0], CUE_LATE)), R_cue=boot(w(a[:, 0, 0], CUE_LATE)),
                     gain=boot(w(a[:, 0, 0] - b[:, 0, 0], CUE_LATE)),
                     gain_after=boot(w(a[:, 0, 0] - b[:, 0, 0], RELEASE)),
                     align=boot(w(a[:, 0, 1], CUE_LATE)), align_none=boot(w(b[:, 0, 1], CUE_LATE)),
                     non_gain=boot(w(a[:, 1, 0] - b[:, 1, 0], CUE_LATE)), non_R=boot(w(a[:, 1, 0], CUE_LATE)),
                     non_R_none=boot(w(b[:, 1, 0], CUE_LATE)), non_align=boot(w(a[:, 1, 1], CUE_LATE)))
            net = np.exp(1j * t[:, 0]).mean(1)
            r["lag_rad"] = round(float(np.angle(net.sum())), 3)
            rng = np.random.default_rng(0)
            bb = np.angle(net[rng.integers(0, len(net), (4000, len(net)))].sum(1) * np.exp(-1j * r["lag_rad"]))
            r["lag_ci"] = [round(float(r["lag_rad"] + q), 3) for q in np.percentile(bb, [2.5, 97.5])]
            r["spread_rad"] = boot(np.sqrt(-2 * np.log(np.abs(net))))
            if mode == "pair":
                r["other_gain"] = boot(w(a[:, 2, 0] - b[:, 2, 0], CUE_LATE)); r["other_align"] = boot(w(a[:, 2, 1], CUE_LATE))
            m = (T >= 60) & (T < 140)              # mean curve over networks: time to half of its late-cue level
            g = (a[:, 0, 1] - b[:, 0, 1])[:, m]
            bs = [g[rng.integers(0, len(g), len(g))].mean(0) for _ in range(500)]
            hl = [T[m][np.argmax(np.convolve(q, np.ones(10) / 10, "same") >= q[200:].mean() / 2)] - 60 for q in [g.mean(0)] + bs]
            r["half_time"] = [round(float(x), 1) for x in (hl[0], *np.percentile(hl[1:], [2.5, 97.5]))]
            out[f"{mode}|{c}|{var}|{i}"] = r
    # paired differences between rules at D = 0.10 and 0.14
    z = np.load(os.path.join(RES, "single.npz"))
    g = lambda c, i, s, m, kind="cue": w(z[f"curve|{c}|learned|{kind}|{i}"][:, s, m], CUE_LATE)
    for i in (1, 2):
        for c in ("pairwise", "glial", "updown", "fixed"):
            for ref in ("fixed", "fixed_fast"):
                if c != ref:
                    out[f"diff|{c}-{ref}|{i}"] = dict(align=boot(g(c, i, 0, 1) - g(ref, i, 0, 1)), R_cue=boot(g(c, i, 0, 0) - g(ref, i, 0, 0)))
    q = np.load(os.path.join(RES, "intrinsic.npz"))
    for c in CONDS:
        out[f"intrinsic|{c}"] = {k: boot(q[f"{k}|{c}"]) for k in ("freq", "push", "push_sd", "pull")}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["intrinsic"]:
        jobs = [(c, n) for c in CONDS for n in range(N_NET)]
        with Pool(4) as p:
            r = p.map(intr, jobs)
        d = {}
        for (c, n), x in zip(jobs, r):
            for k, y in zip(("prof", "freq", "push", "push_sd", "pull", "perm"), x):
                d.setdefault(f"{k}|{c}", []).append(y)
        np.savez_compressed(os.path.join(RES, "intrinsic.npz"), **{k: np.array(x) for k, x in d.items()})
    else:
        o = summary()
        for k, r in o.items():
            print(k, {a: b for a, b in r.items()} if k[:4] in ("diff", "intr") else
                  {a: r[a] for a in ("R_none", "gain", "gain_after", "align", "non_R_none", "non_gain", "non_align", "lag_rad", "lag_ci", "spread_rad", "half_time", "other_gain", "other_align") if a in r})
