"""Small-world networks whose shortcuts favour nearby oscillators:  python run_near_shortcuts.py graphs | run
A rewired edge picks its new end with probability ~ d^-near (near = 0 is the Watts-Strogatz graph of run_sweeps.py; near = 1, 2, 3 here).
Same k, number of edges, seeds and constants as the other sweeps, lengths as in variant G. Writes results/3_ring/small_world/near_shortcuts.csv.gz."""
import csv, gzip, os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")            # one thread per worker process, much faster
from multiprocessing import Pool
import numpy as np
import run_sweeps as S
import sw_model as M
from topology import clustering, mean_path

NEAR, P = (0, 1, 2, 3), (.1, .3, 1)
OUT = os.path.join(S.RESULTS, "near_shortcuts.csv.gz")

def graphs():
    A0 = M.graph(10, 0, 5000)[0]
    C0, L0 = clustering(A0), mean_path(A0)
    for p in P:
        for near in NEAR:
            A = [M.graph(10, p, s, near)[0] for s in range(5000, 5020)]
            assert all((a == a.T).all() and a.sum() == 1000 for a in A)
            print(f"p={p:<4} near={near} C/C0={np.mean([clustering(a) for a in A])/C0:.2f} L/L0={np.mean([mean_path(a) for a in A])/L0:.2f} "
                  f"mean length={np.mean([M.RING[a > 0].mean() for a in A]):.3f} edges longer than 0.05: {np.mean([(M.STEPS[a > 0] > 5).mean() for a in A]):.2f}")

def job(j):
    rule, near, p, x, t = j
    w, E, f = M.simulate(rule, "G", 10, p, x, S.EPS_MAIN, M.BASE_SEED + t, near=near)
    d = M.measure(w, E, f, 10)
    K, v, sc = E["K"], E["v"], M.STEPS[E["src"], E["dst"]] > 5
    d["dphi"] = " ".join(f"{q:.3f}" for q in d["dphi"])
    for n, q in (("pos", K > 0), ("neg", K < 0)):
        d[f"v_{n}"] = round(float(v[q].mean()), 4) if q.any() else None
        d[f"v_sc_{n}"] = round(float(v[q & sc].mean()), 4) if (q & sc).any() else None
    return dict(rule=rule, near=near, p=p, x=x, trial=t, **d)

if __name__ == "__main__":
    if sys.argv[1] == "graphs":
        graphs()
    else:
        t0 = time.time()
        jobs = [(r, near, p, x, t) for t in range(S.TRIALS) for near in NEAR for p in P for r in S.POINTS for x in S.POINTS[r]]
        with Pool() as pool:
            rows = []
            for d in pool.imap(job, jobs, 4):
                rows.append(d)
                if len(rows) % 500 == 0:
                    print(len(rows), "of", len(jobs), round(time.time() - t0), "s", flush=True)
        cols = list(dict.fromkeys(c for d in rows for c in d))
        with gzip.open(OUT, "wt", newline="") as f:
            w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
        print(len(rows), "trials", round(time.time() - t0), "s")
