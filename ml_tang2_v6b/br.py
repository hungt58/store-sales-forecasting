import numpy as np, pandas as pd, json
B=json.load(open("branches.json")); W=("val1","val2","test")
NEURAL=[b for b in B if b.startswith("Neural_")]; GB=[b for b in B if not b.startswith("Neural_")]
def load(w):
    m=pd.read_csv(f"meta_{w}.csv",parse_dates=["date"]); o=pd.read_csv(f"oof_{w}.csv",parse_dates=["date"])
    assert (m.store_nbr.values==o.store_nbr.values).all() and (m.family.values==o.family.values).all()
    z=np.load(f"br_{w}.npz"); M=np.vstack([z[b] for b in B]).astype(np.float64)   # (22,N) log1p-space
    d=m.copy(); d["h"]=(d.date-d.date.min()).dt.days+1; d["ly"]=np.log1p(d.sales); d["lp"]=np.log1p(o.pred.to_numpy()); d["win"]=w
    d["disp"]=M.std(axis=0); d["rng"]=M.max(axis=0)-M.min(axis=0); d["med"]=np.median(M,axis=0)
    d["neu"]=M[[B.index(b) for b in NEURAL]].mean(0); d["gbd"]=M[[B.index(b) for b in GB]].mean(0)
    d["mean"]=M.mean(0)
    return d,M
DATA={w:load(w) for w in W}
