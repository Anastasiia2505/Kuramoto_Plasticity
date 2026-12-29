"""Pairwise rule with the match between axon speed and coupling removed (see ../README.md):  python sorting_test.py
sw_model.py in this folder is the kernel of the parent folder plus the switches sig_mode, t_sw and sw_mode."""
import os, json, time
import numpy as np
import sw_model as M
from multiprocessing import Pool
C={"own":dict(),"swapped":dict(sig_mode=1),"pooled":dict(sig_mode=2),"unsigned":dict(sig_mode=3),
 "freeze":dict(t_steps=38000,t_sw=19000,sw_mode=1),"freeze+swap":dict(t_steps=38000,t_sw=19000,sw_mode=2)}
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),*[".."]*4,"results","3_ring","small_world","sorting_test","sorting_test.json")
def job(a):
    c,p,x,t=a
    w,E,f=M.simulate("pairwise","G",10,p,x,.06,5000+t,**C[c]); m=M.measure(w,E,f,10)
    K,v=E["K"],E["v"]; pos=K>0
    return c,p,x,t,m["R"],m["R2"],m["label"],v.mean(),v[pos].mean(),v[~pos].mean(),(~pos).mean()
if __name__=="__main__":
    t0=time.time()
    J=[(c,p,x,t) for c in C for p in (.3,1) for x in (.9,) for t in range(50)]
    with Pool() as P: r=P.map(job,J,4)
    json.dump(r,open(OUT,"w"))
    from collections import Counter
    for p in (.3,1):
      for x in (.9,):
        for c in C:
            q=[z for z in r if z[:3]==(c,p,x)]; R=np.array([z[4] for z in q])
            print(p,x,f"{c:12s} R med {np.median(R):.2f} IQR {np.percentile(R,25):.2f}-{np.percentile(R,75):.2f} n>0.5 {(R>.5).sum()} | v {np.mean([z[7] for z in q]):.2f} K+ {np.mean([z[8] for z in q]):.2f} K- {np.nanmean([z[9] for z in q]):.2f} Kneg {np.mean([z[10] for z in q]):.2f}",Counter(z[6] for z in q).most_common(2))
    print(time.time()-t0)
