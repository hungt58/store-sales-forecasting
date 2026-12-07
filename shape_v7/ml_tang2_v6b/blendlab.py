import numpy as np, pandas as pd, json, time
from scipy.optimize import minimize
from br import DATA, B, NEURAL, GB, W
SCH="SCHOOL AND OFFICE SUPPLIES"
def opt_simplex(M,y,prior,l2):
    res=minimize(lambda w:np.sqrt(np.mean((w@M-y)**2))+l2*np.sum((w-prior)**2),x0=prior.copy(),bounds=[(0.0,1.0)]*M.shape[0],
                 constraints={"type":"eq","fun":lambda w:np.sum(w)-1.0},method="SLSQP")
    w=np.clip(np.asarray(res.x,dtype=np.float64),0.0,1.0); return w/w.sum()
def hd_mask(d,q=0.2):
    m=np.zeros(len(d),bool); disp=d.disp.to_numpy()
    for f,idx in d.groupby("family").indices.items():
        thr=np.quantile(disp[idx],1-q); m[idx]=disp[idx]>=thr
    return m
def pack(ws,branches):
    bi=[B.index(b) for b in branches]
    M=np.hstack([DATA[w][1][bi] for w in ws]); y=np.concatenate([DATA[w][0].ly.to_numpy() for w in ws])
    fam=np.concatenate([DATA[w][0].family.astype(str).to_numpy() for w in ws]); h=np.concatenate([DATA[w][0].h.to_numpy() for w in ws])
    hd=np.concatenate([hd_mask(DATA[w][0]) for w in ws]); return M,y,fam,h,hd
def fit(ws,branches=None,l2_g=0.05,l2_f=0.05,l2_h=0.05,hbins=((1,4),(5,16)),groups=None,beta=0.5,l2_grp=0.05,hd_reg=False,l2_hd=0.05,school_l2=0.002):
    branches=branches or B
    M,y,fam,h,hd=pack(ws,branches)
    neu=[b.startswith("Neural_") for b in branches]; nn=sum(neu); ng=len(branches)-nn
    prior=np.array([0.60/nn if n else 0.40/ng for n in neu])
    g=fam!=SCH; wg=opt_simplex(M[:,g],y[g],prior,l2_g); wf={}
    for f in sorted(np.unique(fam)):
        m=fam==f; wf[f]=opt_simplex(M[:,m],y[m],wg,school_l2 if f==SCH else l2_f)
    wgh={}
    for bi,(lo,hi) in enumerate(hbins):
        hm=g&(h>=lo)&(h<=hi); wgh[bi]=opt_simplex(M[:,hm],y[hm],wg,l2_h)
    wgrp={}
    if groups:
        for gid in sorted(set(groups.values())):
            fs=[f for f,v in groups.items() if v==gid]; m=np.isin(fam,fs); wgrp[gid]=opt_simplex(M[:,m],y[m],wg,l2_grp)
    whd=opt_simplex(M[:,g&hd],y[g&hd],wg,l2_hd) if hd_reg else None
    return dict(branches=branches,wg=wg,wf=wf,wgh=wgh,hbins=hbins,groups=groups,wgrp=wgrp,beta=beta,whd=whd)
def predict(F,w):
    d,Mall=DATA[w]; bi=[B.index(b) for b in F["branches"]]; M=Mall[bi]; fam=d.family.astype(str).to_numpy(); h=d.h.to_numpy(); hd=hd_mask(d)
    out=np.zeros(len(d)); wg=F["wg"]
    for f in np.unique(fam):
        fm=fam==f; base=F["wf"].get(f,wg)
        if F["groups"] and f in F["groups"]: base=(1-F["beta"])*base+F["beta"]*F["wgrp"][F["groups"][f]]
        if f==SCH: out[fm]=base@M[:,fm]; continue
        for bidx,(lo,hi) in enumerate(F["hbins"]):
            m=fm&(h>=lo)&(h<=hi)
            if not m.any(): continue
            ww=base+(F["wgh"][bidx]-wg)
            if F["whd"] is not None:
                # tách hai chế độ: dòng bất đồng cao cộng thêm hiệu chỉnh trọng số chế độ
                mh=m&hd; ml=m&~hd
                w1=np.clip(ww+(F["whd"]-wg),0,None); w1/=w1.sum(); w0=np.clip(ww,0,None); w0/=w0.sum()
                out[ml]=w0@M[:,ml]; out[mh]=w1@M[:,mh]
            else:
                ww=np.clip(ww,0,None); ww/=ww.sum(); out[m]=ww@M[:,m]
    return np.maximum(out,0)
def score(w,pred): return float(np.sqrt(np.mean((DATA[w][0].ly.to_numpy()-pred)**2)))
def strict(cfg_fn,label,verbose=True):
    """val2 ← trọng số fit từ val1; test ← fit từ val1+val2. cfg_fn(train_ws) trả về dict tham số cho fit()."""
    out={}
    for tr,te in ((("val1",),"val2"),(("val1","val2"),"test")):
        kw=cfg_fn(tr); F=fit(tr,**kw); p=predict(F,te); out[te]=score(te,p); out[te+"_F"]=F; out[te+"_pred"]=p
    if verbose: print(f"{label:58s} val2={out['val2']:.5f} test={out['test']:.5f}  mean={0.5*(out['val2']+out['test']):.5f}",flush=True)
    return out
