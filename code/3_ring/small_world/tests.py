"""Checks run before the sweeps: python tests.py"""
import csv, json, os, time
import numpy as np
import sw_model as M
from topology import clustering, mean_path
from run_sweeps import RESULTS

R = os.path.dirname(RESULTS)

def all_to_all():
    """k = N-1 with 1/N must reproduce the saved all-to-all trials (labels and phase profiles)."""
    jobs = [("pairwise", "figure8_pairwise/sd0.01_50trials", "alpha_v", [(0, .06), (.3, .06), (.4, .06), (.9, .06)]),
            ("glial", "figure8_glial/sd0.01", "alpha_v", [(.1, .06), (.3, .06), (.6, .06), (1, .06)]),
            ("updown", "figure8_myelin_updown/results_sd0.01_vmax1", "rho", [(0, .06), (.5, .06), (1, .06), (4, .06)])]
    for rule, folder, key, pts in jobs:
        saved = {(d[key], d["eps_v"], d["trial"]): d for d in map(json.loads, open(os.path.join(R, folder, "trials.jsonl")))}
        same = n = 0; worst = 0
        for x, e in pts:
            for t in range(5):
                o = saved[x, e, t]
                win, E, f = M.simulate(rule, "G", 99, 0, x, e, 5000 + t, norm=100)
                ref = np.abs(np.array(o["offsets"])) if rule == "updown" else np.array(o["abs_dphi"])
                n += 1; same += M.classify(M.scores(win))[0] == o["label_paper"]
                worst = max(worst, np.abs(np.abs(M.offsets(win)) - np.minimum(ref, 2*np.pi-ref)).max())
        print(f"all-to-all limit, {rule}: {same}/{n} labels equal, largest profile difference {worst:.4f} rad")

def graphs():
    C0, L0 = None, None
    for p in (0, .001, .003, .01, .03, .1, .3, 1):
        C, Lp, g, t = [], [], [], []
        for s in range(5000, 5020):
            A, D = M.graph(10, p, s)
            assert (A == A.T).all() and A.sum() == 1000 and not A.diagonal().any() and A.sum(1).min() > 0
            assert np.allclose(D, D.T) and np.isclose(D[A > 0].mean(), .03)      # T keeps the lattice lengths
            C.append(clustering(A)); Lp.append(mean_path(A)); g.append(M.RING[A > 0].mean())
        C0, L0 = C0 or np.mean(C), L0 or np.mean(Lp)
        print(f"p={p:<6} C/C0={np.mean(C)/C0:.2f} L/L0={np.mean(Lp)/L0:.2f} mean edge length G={np.mean(g):.3f} T=0.030")

def timing():
    for rule, x in (("pairwise", .5), ("glial", .5), ("updown", 1)):
        t = time.time()
        for s in range(5): M.simulate(rule, "G", 10, .1, x, .06, 5000 + s)
        print(rule, "seconds per trial", round((time.time() - t) / 5, 3))

if __name__ == "__main__":
    graphs(); all_to_all(); timing()
