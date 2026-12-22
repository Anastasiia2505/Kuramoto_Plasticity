"""
Checks the Figure 10 shortcut. The Figure 8 runs stored each oscillator's mean phase
offset over the last 100 steps, not the phases at every step. The paper's functional
connectivity (its Eq. 8) is the time average

    D_ij = < cos(theta_i(t) - theta_j(t)) >  over the last 100 steps,

and the plots use cos(offset_i - offset_j) instead. The two agree if the phases are
locked. This script repeats every stored v_max = 1 example trial with the unchanged
Figure 8 simulator (same seeds), computes D_ij exactly, and compares. It also checks
that K and v come out identical, and measures the common frequency Omega.

  python check_against_rerun.py     (about 1 minute on 4 cores)  -> rerun_check.json
"""
import json
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "..", "..", "results", "3_ring")
FIG8 = os.path.join(RESULTS, "figure8_myelin_updown")
os.environ.update(V_MAX="1", OMEGA_STD="0.01")
sys.path.insert(0, os.path.join(HERE, "..", "figure8_myelin_updown"))
import numpy as np
import Ring_figure8_myelin_updown as sim

MATS = os.path.join(FIG8, "results_sd0.01_vmax1", "matrices")


def one(name):
    m = np.load(os.path.join(MATS, name))
    win, K, v = sim.simulate(float(m["rho"]), float(m["eps_v"]), sim.BASE_SEED + int(m["trial"]))
    z = np.exp(1j * win)
    D = (z[:, :, None] * z[:, None, :].conj()).real.mean(0)
    o = m["offsets"]
    err = np.abs(D - np.cos(o[:, None] - o[None, :]))
    freq = (win[-1] - win[0]) / ((sim.WINDOW - 1) * sim.DT)
    return dict(file=name, label=str(m["label"]), D_err_max=float(err.max()),
                D_err_mean=float(err.mean()), K_err_max=float(np.abs(K - m["K"]).max()),
                v_err_max=float(np.abs(v - m["v"]).max()),
                Omega=float(np.median(freq)), Omega_spread=float(freq.std()))


if __name__ == "__main__":
    sim.simulate(1, 0.01, 0)                      # compile (cached) before forking
    with Pool(4) as p:
        res = p.map(one, sorted(os.listdir(MATS)), chunksize=1)
    by = {}
    for r in res:
        by.setdefault(r["label"], []).append(r)
    summ = {k: dict(n=len(t), **{q: max(r[q] for r in t) for q in
                                ("D_err_max", "D_err_mean", "K_err_max", "v_err_max", "Omega_spread")},
                    Omega_median=float(np.median([r["Omega"] for r in t]))) for k, t in by.items()}
    with open(os.path.join(RESULTS, "figure9_10_myelin_updown", "rerun_check.json"), "w") as f:
        json.dump(dict(note="worst case over the stored matrices of each state",
                       by_state=summ, trials=res), f, indent=1)
    for k, s in sorted(summ.items()):
        print(k, {a: round(b, 5) for a, b in s.items()})
