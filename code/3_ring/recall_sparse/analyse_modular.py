"""Statistics of the modular runs. Score: locking of a group to the cue = |mean over repeats of its phasor| in one network, bias removed, so a
chance phase relation between two memories (which differs from network to network) counts as leakage. -> summary_modular.json"""
import json, os
import numpy as np
from analyse_sparse import ci, lag, locking, root
from run_modular import CONDS, D_REC, MUS
from run_sparse import OUT

SETS = ("cued", "mem1", "mem2", "mem3", "unstored0", "unstored_rest")
if __name__ == "__main__":
    out = {}
    for mode in ("separate", "linked"):
        for mu in MUS:
            f = os.path.join(OUT, "raw", f"mod_{mode}_{mu:g}.npz")
            if not os.path.exists(f): continue
            Z = np.load(f)
            for c in CONDS:
                if f"kv|{mode}|{mu:g}|{c}" not in Z: continue
                kv = np.nanmean(Z[f"kv|{mode}|{mu:g}|{c}"], 0) if mu else Z[f"kv|{mode}|{mu:g}|{c}"].mean(0)
                out[f"kv|{mode}|{mu:g}|{c}"] = {b: dict(zip(("n_edges", "K", "absK", "v"), x.round(3).tolist())) for b, x in zip(("within0", "0to1", "0to23"), kv)}
                for D in D_REC:
                    k = f"{mode}|{mu:g}|{c}|cue|{D:g}"
                    z = Z["g|" + k]                       # networks, repeats, sets
                    L = np.stack([locking(z[..., s]) for s in range(6)], 1)
                    r = {"align_" + s: ci(z[..., i].real.mean(1)) for i, s in enumerate(SETS)}
                    r.update({"lock_" + s: root(L[:, i]) for i, s in enumerate(SETS)})
                    r["lock_others"] = root(L[:, 2:4].mean(1) if mode == "linked" else L[:, 1:4].mean(1))
                    r["lag"] = lag(z[..., 0]); r["lag_mem1"] = lag(z[..., 1])
                    r["R"] = Z["R|" + k].mean((0, 1)).round(3).tolist()
                    if k.startswith("separate") and "g|" + k.replace("cue", "none") in Z:
                        n = Z["g|" + k.replace("cue", "none")]
                        r["lock_others_nocue"] = root(np.stack([locking(n[..., s]) for s in (1, 2, 3)], 1).mean(1))
                        r["lock_cued_nocue"] = root(locking(n[..., 0]))
                        r["R_none"] = Z["R|" + k.replace("cue", "none")].mean((0, 1)).round(3).tolist()
                    out[k] = r
    json.dump(out, open(os.path.join(OUT, "summary_modular.json"), "w"), indent=1)
    for k, r in out.items():
        if k[:2] != "kv":
            print(f"{k:32s} A {r['align_cued']} L{r['lock_cued'][0]:.2f} lag {r['lag'][0]:.2f} | mem1 al {r['align_mem1']} L{r['lock_mem1'][0]:.2f} | others L{r['lock_others']} nocue {r.get('lock_others_nocue', [None])[0]} | unst0 L{r['lock_unstored0'][0]:.2f} al {r['align_unstored0'][0]:.2f} | R {r['R']}")
        elif "0.05" in k or "0.75" in k: print(k, r)
