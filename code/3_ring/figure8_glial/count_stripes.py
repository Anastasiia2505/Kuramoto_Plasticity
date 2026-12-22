"""Count weak-coupling stripes in every representative K: mean |K| at each signed ring offset i-j."""
import json,sys,numpy as np
from collections import Counter,defaultdict
d=sys.argv[1]; R=np.load(d+"/K_representatives.npz")
lab={f"{t['xi']}_{t['yi']}_{t['trial']}":t['label_paper'] for t in map(json.loads,open(d+"/trials.jsonl"))}
i=np.arange(100); off=(i[:,None]-i[None,:])%100
C=defaultdict(Counter)
for k in R.files:
    a=np.abs(R[k].astype(float)); p=np.array([a[off==h].mean() for h in range(1,100)])
    p=np.convolve(np.pad(p,2,mode='edge'),np.ones(5)/5,'valid')
    low=p<0.5; C[lab[k]][int((np.diff(np.r_[0,low.astype(int)])==1).sum())]+=1
print({k:dict(v) for k,v in C.items()})
