"""Glial rule with its signal divided by the group size (alpha_v = 3.33) against pairwise and up/down, D = 0.05.
Run first: ONLY=glial ALPHA_STORE=3.3333 D_OV=0.05 python run_overlap.py overlap_glial_scaled      -> summary_overlap_glial_scaled.json"""
import json
import os
import numpy as np

from run_recall import OUT

z, p = (np.load(os.path.join(OUT, "raw", f)) for f in ("overlap_glial_scaled.npz", "overlap.npz"))
ix = np.random.default_rng(0).integers(0, 40, (4000, 40))
f = lambda e, b: [round(float(x), 3) for x in (e, *np.percentile(b, [2.5, 97.5]))]
L = lambda a, i: np.r_[abs(a[:, i].mean()), abs(a[ix][:, :, i].mean(1))]          # estimate, then bootstrap
out = {}
for s in (0, 6, 12, 15):
    g, q, u = z[f"z|glial|{s}|cue|0.05"], p[f"z|pairwise|{s}|cue|0.05"], p[f"z|updown|{s}|cue|0.05"]
    A, B = L(g, 0), L(g, 2)
    sel, sq, su = A - B, L(q, 0) - L(q, 2), L(u, 0) - L(u, 2)
    out[s] = dict(locking_A=f(A[0], A[1:]), locking_B=f(B[0], B[1:]), selectivity=f(sel[0], sel[1:]),
                  selectivity_minus_pairwise=f((sel - sq)[0], (sel - sq)[1:]), lag_A=round(float(np.angle(g[:, 0].mean())), 2),
                  speed_into_A_shared_B=[None if np.isnan(x) else round(float(x), 3) for x in z[f"kv|glial|{s}"].mean(0)[:3, 0, 1]],
                  updown_selectivity_minus_pairwise=f((su - sq)[0], (su - sq)[1:]))
    print(s, out[s])
json.dump(out, open(os.path.join(OUT, "summary_overlap_glial_scaled.json"), "w"), indent=1)
