import json, os
import numpy as np
from analyse_sparse import locking, root
from run_sparse import OUT
Z = np.load(os.path.join(OUT, "raw", "long_cue.npz")); out = {}
for k in Z:
    z = Z[k]                                       # networks, repeats, sets, windows (3 rest, 20 cue)
    f = lambda s, a, b: root(locking(z[:, :, s, a:b].mean(-1)))
    oth = (2, 3) if k.startswith("linked") else (1, 2, 3)
    o = lambda a, b: root(np.mean([locking(z[:, :, s, a:b].mean(-1)) for s in oth], 0))
    out[k] = dict(cued_40_80=f(0, 5, 7), cued_360_400=f(0, 21, 23), partner_40_80=f(1, 5, 7), partner_160_200=f(1, 11, 13), partner_360_400=f(1, 21, 23), others_40_80=o(5, 7), others_360_400=o(21, 23),
                  partner_align_360_400=round(float(z[:, :, 1, 21:23].real.mean()), 3))
json.dump(out, open(os.path.join(OUT, "summary_long_cue.json"), "w"), indent=1)
for k, r in out.items(): print(k, r)
