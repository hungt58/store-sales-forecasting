import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0,".")
import train_v18_full4y_dpgbdt as T
caches={f"v{i}":Path(f"submissions/cache_v{i}") for i in range(9,19)}
cut=T.build_cutoffs(Path("data"))
P={};D={}
for spec in cut[:3]:
    P[spec["tag"]]=T.run_v18_cutoff(spec,Path("data"),caches,4,1,False); D[spec["tag"]]=spec["future_df"]
B=T.V17_BASE_BRANCHES+["Neural_HFV2_Full4Y_MS3","Neural_HFV2_Full4Y_Huber_MS3","Neural_FactorClean_MS3","DirectPanel_Hurdle_CatBoost"]
s2,p2,_,_,_=T.fit_eval_robust_h2(B,[P["val1"]],[D["val1"]],P["val2"],D["val2"],0.05,0.05,0.05)
st,pt,_,_,_=T.fit_eval_robust_h2(B,[P["val1"],P["val2"]],[D["val1"],D["val2"]],P["test"],D["test"],0.05,0.05,0.05)
print("val2",s2,"test",st)
for tag,p in (("val2",p2),("test",pt)):
    d=D[tag][["date","store_nbr","family","sales"]].copy(); d["pred"]=p; d.to_csv(f"outputs/oof_{tag}.csv",index=False)
