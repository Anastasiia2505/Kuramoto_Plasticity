"""Pairwise rule, fast axons, variant G: speed and length of shortcuts split by the sign of the learned coupling (all 50 trials)."""
import json, os
from multiprocessing import Pool
import numpy as np
import sw_model as M
from run_sweeps import RESULTS

def job(a):
    p, t = a
    w, E, f = M.simulate("pairwise", "G", 10, p, .9, .06, 5000 + t)
    z = np.exp(1j * w); D = (z.T @ z.conj()).real / len(w)
    s = M.STEPS[E["src"], E["dst"]] > 5
    pos, De = E["K"] > 0, D[E["src"], E["dst"]]
    return p, [E["v"][s & pos].mean(), E["v"][s & ~pos].mean(), E["d"][s & pos].mean(), E["d"][s & ~pos].mean(),
               (E["K"][De > .5] < 0).mean()]

if __name__ == "__main__":
    out = {}
    with Pool() as pool:
        for p, r in pool.imap_unordered(job, [(p, t) for p in (.1, .3, 1) for t in range(50)]):
            out.setdefault(str(p), []).append(r)
    names = ["v of shortcuts with K > 0", "v of shortcuts with K < 0", "length, K > 0", "length, K < 0", "share of in-phase connected pairs with K < 0"]
    res = {p: dict(zip(names, np.round(np.mean(v, 0), 3).tolist())) for p, v in sorted(out.items())}
    json.dump(res, open(os.path.join(RESULTS, "shortcut_split.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
