import sys, json, importlib.util, os
SCRIPT, OUT = sys.argv[1], sys.argv[2]; sys.argv = ["x", "/tmp/vmax_scratch"]
from multiprocessing import Pool
from collections import Counter
spec=importlib.util.spec_from_file_location("m", SCRIPT); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
def w(j): return m.work(j)
pts=[(0.5,0.06),(1.0,0.06),(2.0,0.06),(4.0,0.06),(10.0,0.06)]
jobs=[(m.ALPHA_V_VALUES.index(a), m.EPS_V_VALUES.index(e), t) for a,e in pts for t in range(10)]
if __name__=="__main__":
    with Pool(4) as p: res=p.map(w, jobs)
    with open(os.path.join(OUT,"trials.jsonl"),"w") as f:
        for r in res: f.write(json.dumps(r)+"\n")
    for a,e in pts:
        rs=[r for r in res if r["alpha_v"]==a and r["eps_v"]==e]
        print(a,e,Counter(r["label_paper"] for r in rs).most_common(3), "v_mean=%.3f"%(sum(r["v_mean"] for r in rs)/len(rs)))
