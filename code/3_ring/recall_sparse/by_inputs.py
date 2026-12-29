"""Recall of single uncued cells against how many stored cells feed them (D = 0.10). -> summary_by_inputs.json"""
import json, os
import numpy as np
from analyse_sparse import Z, locking
from run_sparse import CONDS, OUT, M, Q
out = {}
for g in ("k10_p1", "k10_p0", "k20_p1"):
    for c in CONDS:
        p = Z[f"perm|{g}|{c}"][:, Q:M]; z = np.take_along_axis(Z[f"z|{g}|{c}|learned|cue|0.1"], p[:, None], 2)
        nb = Z[f"nb|{g}|{c}"]; s = np.take_along_axis(nb[:, 0], p, 1).ravel(); q = np.take_along_axis(nb[:, 1], p, 1).ravel()
        L = locking(z).ravel(); bins = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 6), (7, 20)]
        out[f"{g}|{c}"] = {f"{a}-{b}": [int(((s >= a) & (s <= b)).sum()), round(float(np.sqrt(max(L[(s >= a) & (s <= b)].mean(), 0))), 2)] for a, b in bins if ((s >= a) & (s <= b)).any()}
        out[f"{g}|{c}|no cued input, 3-6 stored"] = round(float(np.sqrt(max(L[(q == 0) & (s >= 3) & (s <= 6)].mean(), 0))), 2)
        out[f"{g}|{c}|cued input, 3-6 stored"] = round(float(np.sqrt(max(L[(q > 0) & (s >= 3) & (s <= 6)].mean(), 0))), 2)
json.dump(out, open(os.path.join(OUT, "summary_by_inputs.json"), "w"), indent=1)
for k, v in out.items(): print(k, v)
