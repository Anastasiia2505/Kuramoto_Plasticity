"""Statistics (bootstrap over networks) of all runs in raw/ -> summary.json; prints them. python analyse.py [experiment ...]"""
import json, os, sys
import numpy as np
from run_consol import EXPS, OUT

def boot(x, n=4000):
    x = np.asarray(x, float)
    return [round(float(q), 3) for q in (x.mean(), *np.percentile(x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5]))]

def lag(z):
    m = z.mean(1) if z.ndim > 1 else z; a = np.angle(m.sum())
    b = np.angle(m[np.random.default_rng(0).integers(0, len(m), (4000, len(m)))].sum(1) * np.exp(-1j * a))
    return [round(float(q), 3) for q in (a, *(a + np.percentile(b, [2.5, 97.5])))]

X = ("K_AA_stored", "K_AA_rest", "K_AA_cue", "corr_stored", "corr_rest", "corr_cue", "absK_rest_of_net", "v_AA_stored", "v_AA_rest", "v_AA_cue", "K_rms_move_in_cue")
if __name__ == "__main__":
    out = {}
    for name in sys.argv[1:] or [n for n in (*EXPS, "second", "second_gated", "nostore") if n != "pilot"]:
        f = os.path.join(OUT, "raw", name + ".npz")
        if not os.path.exists(f): continue
        Z = np.load(f); print("\n==", name)
        for k in Z:
            if k[0] != "z": continue
            z = Z[k]
            if name == "nostore":
                r = dict(align=boot(z[:, 0, 0].real), n=len(z)); print(k[2:], r["align"])
            elif name.startswith("second"):
                t = 0 if k.endswith("A") else 1
                r = dict(align=boot(z[:, 0, t].real), other=boot(z[:, 0, 1 - t].real), lag=lag(z[..., t]), n=len(z))
                print(f"{k[2:]:36s} recalled {r['align']} other {r['other']} lag {r['lag'][0]:+.2f}")
            else:
                g, c, D, mode, sp, tau, gg, rest = k[2:].split("|")
                a = z[..., 0].real.mean(1)
                r = dict(align=boot(a), lag=lag(z[..., 0]), R=boot(z[..., 2].real.mean(1)), leak=boot(z[..., 1].real.mean(1)), n=len(a))
                fr, pl = (f"z|{g}|{c}|{D}|{m}|{rest}" for m in ("frozen|frozen|0|0", "plastic|plastic|0|0"))
                src = Z if fr in Z else None
                if src is not None and mode != "frozen": r["minus_frozen"] = boot(a - Z[fr][..., 0].real.mean(1))
                if pl in Z and mode not in ("frozen", "plastic"): r["minus_plastic"] = boot(a - Z[pl][..., 0].real.mean(1))
                r.update(dict(zip(X, np.nanmean(Z["x" + k[1:]], (0, 1)).round(3).tolist())))
                print(f"{k[2:]:48s} al {r['align']} lag {r['lag'][0]:+.2f} leak {r['leak'][0]:.2f} -fr {r.get('minus_frozen')} -pl {r.get('minus_plastic')} corr {r['corr_stored']:.2f} {r['corr_rest']:.2f} {r['corr_cue']:.2f} v {r['v_AA_stored']:.2f} {r['v_AA_cue']:.2f} move {r['K_rms_move_in_cue']:.3f}")
            out[name + "|" + k[2:]] = r
    if not sys.argv[1:]: json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
