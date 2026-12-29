"""Karimian et al. (2019) Figures 7, 8 and 9 for small-world networks, next to the all-to-all ring (k = 10, variant G).

  python figures7_9_small_world.py run      three sets of runs -> fig8_9_runs.npz, fig8_9_stats.json in results/3_ring/small_world
  python figures7_9_small_world.py plot     the PNGs in results/3_ring/small_world/figures/

A small-world graph is random, so there is no single K or v matrix per state. Two answers:
  matrices   ONE graph (graph seed 5000, chosen before looking) with 50 different omega and theta(0) on it; shown is the first
             trial that ends in the most frequent state. All-to-all: same omega and theta(0) seeds.
  distance   |K|, share of K < 0, and v against ring distance, averaged over 50 different graphs (all-to-all: 20 trials)
"""
import json, os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")            # one thread per worker process, much faster
from collections import Counter
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import plot_small_world as B
import run_sweeps as S
import sw_model as M

GRAPH, EPS = 5000, S.EPS_MAIN
NETS = [("p0.1", .1), ("p1", 1), ("all", None)]
NETNAME = {"p0.1": "small-world, p = 0.1", "p1": "random, p = 1", "all": "all-to-all ring"}
RUNS, STATS = (os.path.join(S.RESULTS, f) for f in ("fig8_9_runs.npz", "fig8_9_stats.json"))


def job(j):
    """kind 'one' = fixed graph, 'many' = one graph per trial; all-to-all is the same for both."""
    kind, rule, x, net, p, t = j
    full = p is None
    w, E, f = M.simulate(rule, "G", 99 if full else 10, 0 if full else p, x, EPS, M.BASE_SEED + t, norm=100 if full else None,
                         graph_seed=GRAPH if kind == "one" else None)
    sc = M.scores(w)
    return M.classify(sc)[0], sc["0|1"][0], E["K"], E["v"], M.STEPS[E["src"], E["dst"]], E["src"], E["dst"]


def run():
    pts = [(r, x) for r in B.RULES for x in S.POINTS[r]]
    jobs = [(kind, r, x, net, p, t) for net, p in NETS for kind in (("many",) if p is None else ("one", "many"))
            for r, x in pts for t in range(20 if p is None else S.TRIALS)]
    jobs.sort(key=lambda j: j[4] is not None)                      # slow all-to-all runs first
    t0 = time.time()
    with Pool() as pool:
        res = pool.map(job, jobs, 2)
    print(f"{len(jobs)} trials, {time.time() - t0:.0f} s")
    group = {}
    for j, o in zip(jobs, res):
        group.setdefault(j[:4], []).append((j[5], o))
    store, stats = {}, []
    for (kind, r, x, net), L in group.items():
        n = Counter(o[0] for _, o in L)
        lab = max(n, key=lambda q: (n[q], q != "erratic"))
        K, v, s = (np.concatenate([o[q] for _, o in L]) for q in (2, 3, 4))
        d = dict(kind=kind, rule=r, x=x, net=net, trials=len(L), states=dict(n.most_common()), R=float(np.median([o[1] for _, o in L])),
                 K_neg=float((K < 0).mean()), v_K_pos=float(v[K > 0].mean()), v_K_neg=float(v[K < 0].mean()))
        if kind == "one" or net == "all":
            t, o = next(q for q in L if q[1][0] == lab)
            d.update(shown=lab, shown_trial=t)
            for q, a in zip(("K", "v", "src", "dst"), (o[2], o[3], o[5], o[6])):
                store[f"{r}|{x:g}|{net}|{q}"] = a.astype(np.float32 if q in "Kv" else np.int16)
        if kind == "many":
            c = np.maximum(np.bincount(s, minlength=51), 1)
            for q, y in (("absK", np.abs(K)), ("neg", K < 0), ("v", v)):
                store[f"{r}|{x:g}|{net}|{q}_by_step"] = np.bincount(s, y, 51) / c
            store[f"{r}|{x:g}|{net}|n_by_step"] = np.bincount(s, minlength=51)
        stats.append(d)
    np.savez_compressed(RUNS, **store)
    json.dump(stats, open(STATS, "w"), indent=1)


def fig7():
    by, ref = B.load(), B.load_all_to_all()
    es = [0] + sorted(S.EPS_MAP + [EPS])
    fig, ax = plt.subplots(3, 3, figsize=(15, 11), layout="constrained")
    used = set()
    for r, rule in enumerate(B.RULES):
        for c, (net, p) in enumerate(NETS):
            a = ax[r, c]
            for i, x in enumerate(S.X[rule]):
                for j, e in enumerate(es):
                    L = by[rule, "G", 10, p, x, e] if p else ref[rule, x, e]
                    lab, n = B.top(L)
                    used.add(lab)
                    a.add_patch(plt.Rectangle((i - .5, j - .5), 1, 1, fc=B.COLOR[lab], ec="white", lw=1))
                    if n[lab] < .5 * len(L):
                        a.plot(i + (.33 if (x, e) in [(q, EPS) for q in S.POINTS[rule]] else 0), j + (.33 if (x, e) in [(q, EPS) for q in S.POINTS[rule]] else 0), "o", ms=6, color="white", mec="#777777", mew=.6)
            for x, t in zip(S.POINTS[rule], "ABC"):
                a.text(S.X[rule].index(x), es.index(EPS), t, ha="center", va="center", fontweight="bold", fontsize=11,
                       bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec="black", lw=1))
            a.set(xlim=(-.5, len(S.X[rule]) - .5), ylim=(-.5, len(es) - .5), xlabel=B.PAR[rule])
            a.set_xticks(range(len(S.X[rule])), [f"{x:g}" for x in S.X[rule]])
            a.set_yticks(range(len(es)), [f"{e:g}" for e in es])
            a.tick_params(length=0)
            if r == 0:
                a.set_title(NETNAME[net], fontweight="bold", fontsize=13)
            if c == 0:
                a.set_ylabel(B.NAME[rule].replace(" / ", " /\n") + "\n\nε$_v$", fontsize=12)
    fig.legend(handles=[Patch(fc=B.COLOR[s], label=s if s == "erratic" else f"{{{s}}}") for s in B.COLOR if s in used]
               + [plt.Line2D([], [], ls="", marker="o", ms=7, color="white", mec="#777777", label="fewer than half of the trials agree")],
               loc="outside lower center", ncol=9, frameon=False, fontsize=12)
    fig.suptitle("Figure 7 for small-world networks: most frequent state of 50 trials (k = 10). A, B, C: points of the matrix figures", fontsize=14)
    B.save(fig, "fig7_small_world_maps")


def matrices():
    z, stats, ref = np.load(RUNS), json.load(open(STATS)), B.load_all_to_all()
    for rule in B.RULES:
        fig, ax = plt.subplots(3, 6, figsize=(19, 10.6), layout="constrained")
        for r, (net, p) in enumerate(NETS):
            for c, x in enumerate(S.POINTS[rule]):
                d = next(q for q in stats if q["rule"] == rule and q["x"] == x and q["net"] == net and "shown" in q)
                K, v, i, j = (z[f"{rule}|{x:g}|{net}|{q}"] for q in ("K", "v", "src", "dst"))
                if not p:                                          # all 50 saved trials, not only the 20 rerun here
                    top, n = B.top(ref[rule, x, EPS])
                    assert top == d["shown"], (rule, x, top, d["states"])
                    d["states"], d["trials"] = n, sum(n.values())
                lab = d["shown"] if d["shown"] == "erratic" else "{" + d["shown"] + "}"
                for b, (Q, kw) in enumerate(((K, dict(cmap="RdBu_r", vmin=-1, vmax=1)), (v, dict(cmap="Blues", vmin=0, vmax=1)))):
                    a = ax[r, 3 * b + c]
                    a.set_facecolor("#dedede" if p else "white")
                    if p:
                        im = a.scatter(j + 1, i + 1, c=Q, s=6, marker="s", lw=0, **kw)
                    else:
                        F = np.full((M.N, M.N), np.nan)
                        F[i, j] = Q
                        im = a.imshow(F, origin="lower", extent=(.5, 100.5, .5, 100.5), interpolation="nearest", **kw)
                    a.set(xlim=(0, 101), ylim=(0, 101), aspect="equal", xticks=[1, 50, 100], yticks=[1, 50, 100])
                    note = f"{100 * (K < 0).mean():.0f} % negative" if b == 0 else f"mean v: K>0 {v[K > 0].mean():.2f}, K<0 {v[K < 0].mean():.2f}"
                    head = f"{'ABC'[c]}   {B.PAR[rule]} = {x:g}\n" if r == 0 else ""
                    a.set_title(f"{head}{lab}, {d['states'][d['shown']]}/{d['trials']} trials\n{note}", fontsize=10.5)
                    if 3 * b + c == 0:
                        a.set_ylabel(NETNAME[net] + "\n\noscillator i", fontsize=12)
                    if r == 2:
                        a.set_xlabel("oscillator j")
                    if r == 2 and c == 2:
                        fig.colorbar(im, ax=ax[:, 3 * b:3 * b + 3], location="bottom", shrink=.5, aspect=35,
                                     label="coupling K$_{ij}$ (Figure 8)" if b == 0 else "conduction velocity v$_{ij}$ (Figure 9)")
        fig.suptitle(f"{B.NAME[rule]}: coupling (left) and velocity (right) of the same trials, ε$_v$ = {EPS:g}. Grey = no connection.\n"
                     "p = 0.1 and p = 1 each show one fixed graph; the first trial in the most frequent state", fontsize=14)
        B.save(fig, f"fig8_9_small_world_{rule}")


def distance():
    z = np.load(RUNS)
    fig, ax = plt.subplots(3, 6, figsize=(19, 9.5), sharex=True, layout="constrained")
    for r, rule in enumerate(B.RULES):
        for b, (q, name) in enumerate((("neg", "share of K < 0"), ("v", "mean velocity v"))):
            for c, (net, p) in enumerate(NETS):
                a = ax[r, 3 * b + c]
                for x, col, t in zip(S.POINTS[rule], B.SHADE, "ABC"):
                    y, n = z[f"{rule}|{x:g}|{net}|{q}_by_step"], z[f"{rule}|{x:g}|{net}|n_by_step"]
                    k = np.flatnonzero(n[:50] >= 30)
                    a.plot(k / 100, y[k], "-", marker=".", ms=5, lw=1.6, color=col, label=f"{t}  {B.PAR[rule]} = {x:g}")
                a.set(ylim=(0, 1.1), yticks=np.arange(0, 1.01, .2), xlim=(0, .5))
                a.grid(axis="y", color="#e8e8e8", lw=.8)
                if r == 0:
                    a.set_title(NETNAME[net], fontweight="bold")
                if r == 2:
                    a.set_xlabel("ring distance d$_{ij}$")
                if c == 0:
                    a.set_ylabel((B.NAME[rule].replace(" / ", " /\n") + "\n\n" if b == 0 else "") + name)
        ax[r, 0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle(f"Couplings and velocities against ring distance, averaged over graphs (50 graphs; all-to-all 20 trials; ε$_v$ = {EPS:g})", fontsize=14)
    B.save(fig, "fig8_9_vs_distance")


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else [f() for f in (fig7, matrices, distance)]
