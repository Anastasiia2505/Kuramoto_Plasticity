"""
Small-world sweeps for the three velocity rules (resumable).

  python run_sweeps.py p_sweep      k = 10, eps_v = 0 and 0.06, all alpha_v (or rho), 8 values of p, variants G and T
  python run_sweeps.py maps         adds eps_v = 0.02, 0.04, 0.08, 0.10 at p = 0, 0.01, 0.1, 1 (Figure 7 state maps)
  python run_sweeps.py degree       k = 4, 20, 40 at p = 0 and 0.1, eps_v = 0.06, three points per rule, variant G
  python run_sweeps.py control      no plasticity at all (K = 1, v = 0.14), k = 10, 8 values of p, variants G and T
  python run_sweeps.py pack         writes trials.csv.gz and phase_offsets.npz to results/3_ring/small_world from the raw lines
50 trials per point, seeds 5000-5049 (a new graph per seed). p = 0 is the same network in G and T, so it is run once;
eps_v = 0 freezes v, so all rules and alpha_v share that run.
Env: RAW = folder for the raw JSON lines (default results/3_ring/small_world/raw).
"""
import csv, gzip, json, os, sys, time
from multiprocessing import Pool

import numpy as np
import sw_model as M

P = [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]
MAP_P = [0, 0.01, 0.1, 1]
ALPHA = [0, 0.1, 0.14, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
X = {"pairwise": ALPHA, "glial": ALPHA, "updown": [0, 0.14, 0.5, 1, 2, 3, 4, 5, 6, 8, 10]}
POINTS = {"pairwise": [0, 0.3, 0.9], "glial": [0.1, 0.6, 1], "updown": [0.14, 1, 4]}      # slow, middle, fast axons
EPS_MAIN, EPS_MAP = 0.06, [0.02, 0.04, 0.08, 0.10]
TRIALS = 50
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "results", "3_ring", "small_world")
RAW = os.environ.get("RAW", os.path.join(RESULTS, "raw"))


def jobs(kind):
    for t in range(TRIALS):
        if kind == "p_sweep":
            for p in P:
                for var in ("G",) if p == 0 else ("G", "T"):
                    yield "frozen", var, 10, p, 0, 0, t
                    for r in X:
                        for x in X[r]:
                            yield r, var, 10, p, x, EPS_MAIN, t
        elif kind == "maps":
            for p in MAP_P:
                for var in ("G",) if p == 0 else ("G", "T"):
                    for r in X:
                        for x in X[r]:
                            for e in EPS_MAP:
                                yield r, var, 10, p, x, e, t
        elif kind == "control":
            for p in P:
                for var in ("G",) if p == 0 else ("G", "T"):
                    yield "fixed", var, 10, p, 0, 0, t
        elif kind == "degree":
            for k in (4, 20, 40):
                for p in (0, 0.1):
                    for r in X:
                        for x in POINTS[r]:
                            yield r, "G", k, p, x, EPS_MAIN, t


def work(j):
    rule, var, k, p, x, e, t = j
    w, E, f = M.simulate(rule if rule in X else "pairwise", var, k, p, x, e, M.BASE_SEED + t, eps_s=0.0 if rule == "fixed" else M.EPS_S)
    return dict(rule=rule, variant=var, k=k, p=p, x=x, eps_v=e, trial=t, **M.measure(w, E, f, k))


def load():
    out = []
    for kind in ("p_sweep", "maps", "degree", "control"):
        f = os.path.join(RAW, kind + ".jsonl")
        if os.path.exists(f):
            out += [json.loads(s) for s in open(f)]
    return out


def main(kind):
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, kind + ".jsonl")
    key = lambda d: tuple(d[q] for q in ("rule", "variant", "k", "p", "x", "eps_v", "trial"))
    done = {key(json.loads(s)) for s in open(path)} if os.path.exists(path) else set()
    todo = [j for j in jobs(kind) if j not in done]
    print(f"{kind}: {len(done)} done, {len(todo)} to run", flush=True)
    t0 = time.time()
    with Pool() as pool, open(path, "a") as f:
        for n, r in enumerate(pool.imap_unordered(work, todo, 8), 1):
            f.write(json.dumps(r) + "\n")
            if n % 2000 == 0 or n == len(todo):
                f.flush()
                el = (time.time() - t0) / 60
                print(f"[{n}/{len(todo)}] {el:.1f} min, about {el / n * (len(todo) - n):.0f} min left", flush=True)


def pack():
    rows = sorted(load(), key=lambda d: (d["rule"], d["variant"], d["k"], d["p"], d["eps_v"], d["x"], d["trial"]))
    out = RESULTS
    ph = np.array([np.rint(np.array(d.pop("dphi")) * 1000) for d in rows], np.int16)
    np.savez_compressed(os.path.join(out, "phase_offsets.npz"), milliradians=ph)       # row n = row n of the csv
    cols = list(dict.fromkeys(c for d in rows for c in d))
    with gzip.open(os.path.join(out, "trials.csv.gz"), "wt", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "trials packed")


if __name__ == "__main__":
    pack() if sys.argv[1] == "pack" else main(sys.argv[1])
