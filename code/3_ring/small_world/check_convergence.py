"""Do labels depend on the run length (190 vs 760 time units) or on the time step (0.01 vs 0.005)? 10 trials per point."""
import json, os
from collections import Counter
from multiprocessing import Pool
import numpy as np
import sw_model as M
from run_sweeps import RESULTS

PTS = [("pairwise", 0), ("pairwise", .3), ("pairwise", .9), ("glial", .1), ("glial", 1), ("updown", 1), ("updown", 4)]

def job(a):
    rule, x, p, var, t = a
    out = []
    for steps, dt in ((19000, .01), (76000, .01), (38000, .005)):
        w, E, f = M.simulate(rule, var, 10, p, x, .06, 5000 + t, t_steps=steps, dt=dt)
        out.append(M.measure(w, E, f, 10))
    return a, out

if __name__ == "__main__":
    jobs = [(r, x, p, "G", t) for r, x in PTS for p in (0, .1, 1) for t in range(10)]
    res = {}
    with Pool() as pool:
        for a, o in pool.imap_unordered(job, jobs, 4):
            res.setdefault(a[:3], []).append(o)
    rows = []
    for key in sorted(res):
        o = res[key]
        c = [dict(Counter(q[i]["label"] for q in o).most_common(3)) for i in range(3)]
        row = dict(rule=key[0], x=key[1], p=key[2], base=c[0], long=c[1], half_dt=c[2],
                   same_long=sum(q[0]["label"] == q[1]["label"] for q in o), same_dt=sum(q[0]["label"] == q[2]["label"] for q in o),
                   R=[round(float(np.mean([q[i]["R"] for q in o])), 3) for i in range(3)],
                   best=[round(float(np.mean([q[i]["best"] for q in o])), 3) for i in range(3)],
                   R_local=[round(float(np.mean([q[i]["R_local"] for q in o])), 3) for i in range(3)],
                   freq_sd=[round(float(np.mean([q[i]["freq_sd"] for q in o])), 4) for i in range(3)],
                   wide=dict(Counter(q[1]["label_wide"] for q in o).most_common(4)))
        rows.append(row); print(row)
    json.dump(rows, open(os.path.join(RESULTS, "convergence.json"), "w"), indent=1)
