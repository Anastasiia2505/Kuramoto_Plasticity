"""All figures and summary.json from the saved trials:  python plot_small_world.py [figure names]
All-to-all references are read from figure8_pairwise, figure8_glial and figure8_myelin_updown (v_max = 1) in results/3_ring."""
import csv, glob, gzip, json, os, sys
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import run_sweeps as S
import sw_model as M

RINGDIR = os.path.dirname(S.RESULTS)
OUT = os.path.join(S.RESULTS, "figures")
N = M.N
RULES = ["pairwise", "glial", "updown"]
NAME = {"pairwise": "Pairwise (Karimian)", "glial": "Glial", "updown": "Myelination / demyelination"}
PAR = {"pairwise": "α$_v$", "glial": "α$_v$", "updown": "ρ"}
SPEED = ["slow axons", "medium axons", "fast axons"]
COLOR = {"0,s": "#3b4fa0", "0,d": "#e02020", "0.5,s": "#85c1e9", "0.5,d": "#ff7fbf", "1,s": "#ff9f1c", "1,d": "#f2e22a",
         "1.5,s": "#17a589", "1.5,d": "#8ec63f", "2,s": "#7d3c98", "2,d": "#c39bd3", "erratic": "#999999"}
SHADE = ["#9ec5f4", "#3987e5", "#104281"]           # slow, medium, fast
SEP = {"lat": "#2a78d6", "sc": "#eb6834"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "axes.edgecolor": "#888888", "axes.linewidth": .8,
                     "axes.spines.top": False, "axes.spines.right": False})


def breaks(ph):
    """Ring neighbours more than 90 degrees apart (out of 100): few = blocks along the ring, about 50 = scattered."""
    return int((np.cos(np.array(ph) - np.roll(ph, 1)) < 0).sum())


def load():
    """(rule, variant, k, p, x, eps_v) -> trials; p = 0 is copied to variant T, the eps_v = 0 row to every rule and x."""
    if glob.glob(os.path.join(S.RAW, "*.jsonl")):
        rows = S.load()
    else:
        with gzip.open(os.path.join(S.RESULTS, "trials.csv.gz"), "rt", newline="") as f:
            rows = [{c: (q if c in ("rule", "variant", "label", "label_wide") else float(q)) for c, q in d.items() if q != ""}
                    for d in csv.DictReader(f)]
        ph = np.load(os.path.join(S.RESULTS, "phase_offsets.npz"))["milliradians"] / 1000
        for d, q in zip(rows, ph):
            d["dphi"] = q
    by = defaultdict(list)
    for d in rows:
        d["trial"], d["k"] = int(d["trial"]), int(d["k"])
        d["breaks"] = breaks(d["dphi"])
        for var in ("G", "T") if d["p"] == 0 else (d["variant"],):
            for r in [*RULES, "frozen"] if d["rule"] == "frozen" else (d["rule"],):
                for x in S.X.get(r, [0]) if d["rule"] in ("frozen", "fixed") else (d["x"],):
                    by[r, var, d["k"], d["p"], x, d["eps_v"]].append(d)
    for L in by.values():
        L.sort(key=lambda d: d["trial"])
    return by


def load_all_to_all():
    """(rule, x, eps_v) -> trials with label, |phase offset| and R = |mean exp(i theta)|, from the saved Figure 8 runs."""
    by = defaultdict(list)
    for rule, folder, key in (("pairwise", "figure8_pairwise/sd0.01_50trials", "alpha_v"),
                              ("glial", "figure8_glial/sd0.01", "alpha_v"),
                              ("updown", "figure8_myelin_updown/results_sd0.01_vmax1", "rho")):
        for d in map(json.loads, open(os.path.join(RINGDIR, folder, "trials.jsonl"))):
            if d["trial"] >= S.TRIALS:
                continue
            q = dict(trial=d["trial"], label=d["label_paper"])
            if rule == "updown":
                q["dphi"], q["R"] = np.array(d["offsets"]), d["r1_0"]
            else:
                q["dphi"] = np.array(d["abs_dphi"])
                q["R"] = d["scores"]["0|1"]["r1"] if rule == "pairwise" else None
            for x in S.X[rule] if d["eps_v"] == 0 else (d[key],):
                by[rule, x, d["eps_v"]].append(q)
    for L in by.values():
        L.sort(key=lambda d: d["trial"])
    return by


def glial_R(ref):
    """The glial file has no R, so rerun the three reference points (identical seeds and code path, tests.py)."""
    path = os.path.join(S.RESULTS, "glial_all_to_all_R.json")
    if os.path.exists(path):
        saved = json.load(open(path))
    else:
        from multiprocessing import Pool
        jobs = [(x, t) for x in S.POINTS["glial"] for t in range(S.TRIALS)]
        with Pool() as pool:
            out = pool.map(_glial_job, jobs)
        saved = {str(x): [o for (q, _), o in zip(jobs, out) if q == x] for x in S.POINTS["glial"]}
        json.dump(saved, open(path, "w"))
    for x in S.POINTS["glial"]:
        for d, (lab, R) in zip(ref["glial", x, S.EPS_MAIN], saved[str(x)]):
            assert d["label"] == lab
            d["R"] = R


def _glial_job(j):
    w, _, _ = M.simulate("glial", "G", 99, 0, j[0], S.EPS_MAIN, M.BASE_SEED + j[1], norm=100)
    sc = M.scores(w)
    return M.classify(sc)[0], round(sc["0|1"][0], 4)


def top(L):
    c = Counter(d["label"] for d in L)
    return max(c, key=lambda q: (c[q], q != "erratic")), c


def rep(L):
    lab, c = top(L)
    return next(d for d in L if d["label"] == lab), lab, c[lab]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=130)
    plt.close(fig)
    print("saved", name)


def px(p):
    return S.P.index(p)


def pticks(a, extra=True):
    lab = [f"{p:g}" for p in S.P] + (["all-to-\nall"] if extra else [])
    a.set_xticks(range(len(lab)), lab, fontsize=9)


def sync(by, ref):
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.6), sharey=True, layout="constrained")
    for c, r in enumerate(RULES):
        for row, var in enumerate("GT"):
            a = ax[row, c]
            for x, col, nm in zip(S.POINTS[r], SHADE, SPEED):
                L = [[d["R"] for d in by[r, var, 10, p, x, S.EPS_MAIN]] for p in S.P]
                a.fill_between(range(len(S.P)), [np.percentile(q, 25) for q in L], [np.percentile(q, 75) for q in L], color=col, alpha=.15, lw=0)
                a.plot([np.median(q) for q in L], "-o", color=col, lw=2, ms=6, label=f"{nm}, {PAR[r]} = {x:g}")
                a.plot(len(S.P), np.median([d["R"] for d in ref[r, x, S.EPS_MAIN]]), "D", color=col, ms=8, mec="white")
            pticks(a)
            a.axvline(len(S.P) - .5, color="#bbbbbb", lw=.8)
            a.set(ylim=(0, 1), xlabel="rewiring probability p")
            a.grid(axis="y", color="#e8e8e8", lw=.8)
            if row == 0:
                a.set_title(NAME[r], fontweight="bold")
                a.legend(frameon=False, fontsize=9.5, loc="upper left")
        ax[0, 0].set_ylabel("G: shortcuts are long axons\n\nglobal synchrony R")
        ax[1, 0].set_ylabel("T: shortcuts as short as lattice edges\n\nglobal synchrony R")
    fig.suptitle("Global synchrony against rewiring (k = 10, ε$_v$ = 0.06, median and middle half of 50 trials)", fontsize=13)
    save(fig, "sync_vs_p")


def states(by, ref):
    fig, ax = plt.subplots(3, 6, figsize=(19, 9), sharey=True, layout="constrained")
    used = set()
    for r, rule in enumerate(RULES):
        for v, var in enumerate("GT"):
            for c, x in enumerate(S.POINTS[rule]):
                a = ax[r, 3 * v + c]
                bars = [by[rule, var, 10, p, x, S.EPS_MAIN] for p in S.P] + [ref[rule, x, S.EPS_MAIN]]
                for i, L in enumerate(bars):
                    n, base = Counter(d["label"] for d in L), 0
                    for s in COLOR:
                        if n[s]:
                            used.add(s)
                            a.bar(i + (.3 if i == len(S.P) else 0), 100 * n[s] / len(L), .86, bottom=base, color=COLOR[s], ec="white", lw=.8)
                            base += 100 * n[s] / len(L)
                a.set_xticks([*range(len(S.P)), len(S.P) + .3], [f"{p:g}" for p in S.P] + ["all"], fontsize=8, rotation=60)
                a.set_title(f"{PAR[rule]} = {x:g} ({SPEED[c]})", fontsize=10.5)
                if 3 * v + c == 0:
                    a.set_ylabel(NAME[rule].replace(" / ", " /\n") + "\n\n% of trials", fontweight="bold")
                if r == 2:
                    a.set_xlabel("rewiring probability p")
    fig.legend(handles=[Patch(fc=COLOR[s], label=s if s == "erratic" else f"{{{s}}}") for s in COLOR if s in used],
               loc="outside lower center", ncol=11, frameon=False)
    fig.suptitle("Share of 50 trials in each state.  Left three columns: variant G (shortcuts are long axons).  "
                 "Right three: variant T (shortcuts as short as lattice edges).  \"all\" = all-to-all ring", fontsize=12)
    save(fig, "states_vs_p")


SHOWP = [0, 0.01, 0.1, 0.3, 1]


def profiles(by, ref, var):
    fig, ax = plt.subplots(9, 6, figsize=(16, 19), sharex=True, sharey=True, layout="constrained")
    for r, rule in enumerate(RULES):
        for c, x in enumerate(S.POINTS[rule]):
            for q in range(6):
                a = ax[3 * r + c, q]
                L = by[rule, var, 10, SHOWP[q], x, S.EPS_MAIN] if q < 5 else ref[rule, x, S.EPS_MAIN]
                d, lab, n = rep(L)
                ph = np.abs(np.angle(np.exp(1j * np.array(d["dphi"]))))
                a.plot(np.arange(1, N + 1), ph, ".", ms=4.5, color="#2b3a8c" if q < 5 else "#666666")
                a.set(ylim=(-.12, np.pi + .12), yticks=[0, np.pi / 2, np.pi], yticklabels=["0", "π/2", "π"], xticks=[1, 50, 100])
                head = ("p = %g" % SHOWP[q] if q < 5 else "all-to-all") + "\n" if 3 * r + c == 0 else ""
                a.set_title(f"{head}{lab if lab == 'erratic' else '{' + lab + '}'}, {n}/{len(L)}", fontsize=10.5)
                if q == 0:
                    a.set_ylabel(f"{NAME[rule].split(' (')[0].replace(' / ', '/ ')}\n{PAR[rule]} = {x:g}, {SPEED[c]}\n|Δφ$_{{1,i}}$|", fontsize=10)
                if 3 * r + c == 8:
                    a.set_xlabel("oscillator i")
    what = "G (shortcuts are long axons)" if var == "G" else "T (shortcuts as short as lattice edges)"
    fig.suptitle(f"Phase profiles, variant {what}, k = 10, ε$_v$ = 0.06\n"
                 "Each panel: the first trial that has the most frequent state; above it, that state and how many trials have it", fontsize=13)
    save(fig, f"phase_profiles_{var}")


def matrices(by, ref):
    """K_ij on the edges, for the trials of the fast-axon rows of phase_profiles_G (rerun; the runs are deterministic)."""
    fig, ax = plt.subplots(3, 6, figsize=(17, 9.2), layout="constrained")
    for r, rule in enumerate(RULES):
        x = S.POINTS[rule][2]
        for q in range(6):
            a = ax[r, q]
            L = by[rule, "G", 10, SHOWP[q], x, S.EPS_MAIN] if q < 5 else ref[rule, x, S.EPS_MAIN]
            d, lab, n = rep(L)
            w, E, f = M.simulate(rule, "G", 10 if q < 5 else 99, SHOWP[q] if q < 5 else 0, x, S.EPS_MAIN, M.BASE_SEED + d["trial"],
                                 norm=None if q < 5 else 100)
            assert M.classify(M.scores(w))[0] == lab
            a.set_facecolor("white")
            if q < 5:
                im = a.scatter(E["dst"] + 1, E["src"] + 1, c=E["K"], s=5, marker="s", lw=0, cmap="RdBu_r", vmin=-1, vmax=1)
            else:
                K = np.full((N, N), np.nan)
                K[E["src"], E["dst"]] = E["K"]
                a.imshow(K, origin="lower", extent=(.5, 100.5, .5, 100.5), cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
            a.set(xlim=(0, 101), ylim=(0, 101), aspect="equal", xticks=[1, 50, 100], yticks=[1, 50, 100])
            a.set_title(("p = %g" % SHOWP[q] if q < 5 else "all-to-all") + f"   {{{lab}}}\n{100 * (E['K'] < 0).mean():.0f} % of couplings negative", fontsize=10.5)
            if q == 0:
                a.set_ylabel(f"{NAME[rule].replace(' / ', ' /' + chr(10))}\n{PAR[rule]} = {x:g}\noscillator i")
            if r == 2:
                a.set_xlabel("oscillator j")
    fig.colorbar(im, ax=ax, shrink=.4, label="coupling K$_{ij}$", ticks=[-1, 0, 1])
    fig.suptitle("Coupling matrices for fast axons, variant G (white = no connection)", fontsize=13)
    save(fig, "coupling_matrices_G")


def shortcuts(by, ref):
    fig, ax = plt.subplots(3, 3, figsize=(14, 10.5), layout="constrained", sharex=True)
    ps = S.P[2:]                                                     # below this most graphs have no shortcut
    for c, rule in enumerate(RULES):
        x = S.POINTS[rule][2]
        for row, (q, lab) in enumerate((("K", "mean coupling K"), ("v", "mean speed v"), ("tau", "mean delay τ"))):
            a = ax[row, c]
            for part, nm in (("lat", "lattice edges"), ("sc", "shortcuts")):
                for var, ls in (("G", "-"), ("T", ":")):
                    y = [np.mean([d[f"{q}_{part}"] for d in by[rule, var, 10, p, x, S.EPS_MAIN] if f"{q}_{part}" in d]) for p in ps]
                    a.plot(y, ls, marker="o", ms=6, lw=2, color=SEP[part], label=f"{nm}, {var}")
            a.set_xticks(range(len(ps)), [f"{p:g}" for p in ps])
            a.set_ylim(0, {"K": 1, "v": 1.1, "tau": 2.6}[q])
            a.grid(axis="y", color="#e8e8e8", lw=.8)
            if c == 0:
                a.set_ylabel(lab)
            if row == 0:
                a.set_title(f"{NAME[rule]}, {PAR[rule]} = {x:g}", fontweight="bold", fontsize=11)
            if row == 2:
                a.set_xlabel("rewiring probability p")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("What learning does to shortcuts and lattice edges (fast axons, mean of 50 trials)", fontsize=13)
    save(fig, "shortcut_fate")


def maps(by, ref):
    EPS = [0] + sorted(S.EPS_MAP + [S.EPS_MAIN])
    for var in "GT":
        fig, ax = plt.subplots(3, 5, figsize=(20, 10.2), layout="constrained")
        used = set()
        for r, rule in enumerate(RULES):
            for q in range(5):
                a = ax[r, q]
                for i, x in enumerate(S.X[rule]):
                    for j, e in enumerate(EPS):
                        L = by[rule, var, 10, S.MAP_P[q], x, e] if q < 4 else ref[rule, x, e]
                        lab, n = top(L)
                        used.add(lab)
                        a.add_patch(plt.Rectangle((i - .5, j - .5), 1, 1, fc=COLOR[lab], ec="white", lw=1))
                        if n[lab] < .5 * len(L):
                            a.plot(i, j, "o", ms=5, color="white", mec="#777777", mew=.6)
                a.set(xlim=(-.5, len(S.X[rule]) - .5), ylim=(-.5, len(EPS) - .5))
                a.set_xticks(range(len(S.X[rule])), [f"{x:g}" for x in S.X[rule]], fontsize=8)
                a.set_yticks(range(len(EPS)), [f"{e:g}" for e in EPS], fontsize=8)
                a.tick_params(length=0)
                a.set_xlabel(PAR[rule])
                if r == 0:
                    a.set_title("p = %g" % S.MAP_P[q] if q < 4 else "all-to-all ring", fontweight="bold")
                if q == 0:
                    a.set_ylabel(NAME[rule].replace(" / ", " /\n") + "\n\nε$_v$")
        fig.legend(handles=[Patch(fc=COLOR[s], label=s if s == "erratic" else f"{{{s}}}") for s in COLOR if s in used]
                   + [plt.Line2D([], [], ls="", marker="o", ms=6, color="white", mec="#777777", label="dot: fewer than half of the trials agree")],
                   loc="outside lower center", ncol=12, frameon=False)
        fig.suptitle("Most frequent state, k = 10, variant " + ("G (shortcuts are long axons)" if var == "G" else "T (shortcuts as short as lattice edges)"), fontsize=13)
        save(fig, f"state_maps_{var}")


def degree(by, ref):
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.4), sharey=True, layout="constrained")
    ks = [4, 10, 20, 40]
    for c, rule in enumerate(RULES):
        for row, p in enumerate((0, .1)):
            a, base = ax[row, c], None
            for i, x in enumerate(S.POINTS[rule]):
                for j, k in enumerate(ks + [99]):
                    L = by[rule, "G", k, p, x, S.EPS_MAIN] if k < 99 else ref[rule, x, S.EPS_MAIN]
                    n, b = Counter(d["label"] for d in L), 0
                    for s in COLOR:
                        if n[s]:
                            a.bar(i * 6 + j, 100 * n[s] / len(L), .86, bottom=b, color=COLOR[s], ec="white", lw=.8)
                            b += 100 * n[s] / len(L)
            a.set_xticks([i * 6 + j for i in range(3) for j in range(5)], (ks + ["all"]) * 3, fontsize=9)
            for i, x in enumerate(S.POINTS[rule]):
                a.text(i * 6 + 2, 103, f"{PAR[rule]} = {x:g}", ha="center", fontsize=10)
            a.set_ylim(0, 112)
            a.set_yticks([0, 50, 100])
            if row == 0:
                a.set_title(NAME[rule], fontweight="bold")
            else:
                a.set_xlabel("neighbours per oscillator, k")
            if c == 0:
                a.set_ylabel(f"p = {p:g}\n\n% of trials")
    fig.legend(handles=[Patch(fc=COLOR[s], label=s if s == "erratic" else f"{{{s}}}") for s in COLOR],
               loc="outside lower center", ncol=11, frameon=False)
    fig.suptitle("States against the number of neighbours, without rewiring (top) and with p = 0.1 (bottom), variant G, 50 trials", fontsize=13)
    save(fig, "states_vs_k")


def graphdist(by, ref):
    """Phase profile of the pairwise rule against ring position and against graph distance from oscillator 1."""
    x, ps = .9, [0, .03, .1, .3, 1]
    fig, ax = plt.subplots(2, 5, figsize=(16, 6), sharey=True, layout="constrained")
    for q, p in enumerate(ps):
        d, lab, n = rep(by["pairwise", "G", 10, p, x, S.EPS_MAIN])
        ph = np.abs(np.angle(np.exp(1j * np.array(d["dphi"]))))
        A = M.graph(10, p, M.BASE_SEED + d["trial"])[0]
        dist = np.full(N, -1); dist[0] = 0; front = [0]
        while front:
            nxt = [w for u in front for w in np.flatnonzero(A[u]) if dist[w] < 0]
            for w in nxt:
                dist[w] = dist[front[0]] + 1
            front = sorted(set(nxt))
        ax[0, q].plot(np.arange(1, N + 1), ph, ".", color="#2b3a8c")
        ax[0, q].set(title=f"p = {p:g}\n{{{lab}}}, {n}/50", xlabel="oscillator i", xticks=[1, 50, 100])
        jit = np.random.default_rng(0).uniform(-.18, .18, N)
        ax[1, q].plot(dist + jit, ph, ".", color="#2b3a8c")
        ax[1, q].set(xlabel="steps in the graph from oscillator 1", xticks=range(0, dist.max() + 1, 1 if dist.max() < 7 else 2))
        for a in ax[:, q]:
            a.set(ylim=(-.12, np.pi + .12), yticks=[0, np.pi / 2, np.pi], yticklabels=["0", "π/2", "π"])
    ax[0, 0].set_ylabel("|Δφ$_{1,i}$|"); ax[1, 0].set_ylabel("|Δφ$_{1,i}$|")
    fig.suptitle("Phase profiles against ring position (top) and graph distance (bottom), pairwise rule, α$_v$ = 0.9, variant G", fontsize=13)
    save(fig, "profiles_vs_graph_distance")


def control(by, ref):
    """No plasticity at all against plastic coupling with frozen speeds: what coupling plasticity does to the small-world effect."""
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.6), sharey=True, layout="constrained")
    used = set()
    for q, (rule, var) in enumerate((("fixed", "T"), ("frozen", "T"), ("fixed", "G"), ("frozen", "G"))):
        a = ax[q]
        for i, p in enumerate(S.P):
            L = by.get((rule, var, 10, p, 0, 0)) or by[rule, "G", 10, 0, 0, 0]
            n, b = Counter(d["label"] for d in L), 0
            for s in COLOR:
                if n[s]:
                    used.add(s)
                    a.bar(i, 100 * n[s] / len(L), .86, bottom=b, color=COLOR[s], ec="white", lw=.8)
                    b += 100 * n[s] / len(L)
            a.text(i, 102, f"{np.median([d['R'] for d in L]):.2f}", ha="center", fontsize=9)
        pticks(a, False)
        a.set_ylim(0, 110)
        a.set_yticks([0, 50, 100])
        a.set_xlabel("rewiring probability p")
        a.set_title(("Fixed coupling K = 1" if rule == "fixed" else "Plastic coupling") + f", variant {var}", fontweight="bold", fontsize=11)
    ax[0].set_ylabel("% of 50 trials")
    fig.legend(handles=[Patch(fc=COLOR[s], label=s if s == "erratic" else f"{{{s}}}") for s in COLOR if s in used], loc="outside lower center", ncol=11, frameon=False)
    fig.suptitle("Shortcuts synchronise the network only if coupling is fixed and shortcuts are short (speeds fixed at 0.14; numbers = median synchrony R)", fontsize=12.5)
    save(fig, "control_no_plasticity")


def summary(by, ref):
    keys = ("R", "R2", "best", "R_local", "K_lat", "K_sc", "Kneg_lat", "Kneg_sc", "v_lat", "v_sc", "tau_lat", "tau_sc", "corr_KD", "freq_sd", "breaks")
    out = []
    for (r, var, k, p, x, e), L in sorted(by.items()):
        q = dict(rule=r, variant=var, k=k, p=p, x=x, eps_v=e, trials=len(L), states=dict(Counter(d["label"] for d in L).most_common()))
        for c in keys:
            v = [d[c] for d in L if d.get(c) is not None]
            if v:
                q[c] = round(float(np.mean(v)), 3)
        out.append(q)
    with open(os.path.join(S.RESULTS, "summary.json"), "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(q) for q in out) + "\n]\n")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(S.RESULTS, exist_ok=True)
    by, ref = load(), load_all_to_all()
    glial_R(ref)
    figs = {"sync": sync, "states": states, "profiles_G": lambda b, r: profiles(b, r, "G"), "profiles_T": lambda b, r: profiles(b, r, "T"),
            "matrices": matrices, "shortcuts": shortcuts, "graphdist": graphdist, "degree": degree, "maps": maps, "control": control, "summary": summary}
    for name in sys.argv[1:] or figs:
        figs[name](by, ref)
