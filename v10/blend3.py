import numpy as np, pandas as pd
from blend2 import load, FR, rm, apply
R='/home/claude/work/store-sales-forecasting/runs/C2'
import sys; sys.path.insert(0,'/home/claude/work/store-sales-forecasting')
from src import backtest as B
def gb(n):
    z=np.load(f'{R}/{n}/2Y_ByFam_Rec_LGBM.npy').astype(np.float64); _,fut=B.window_frames(n)
    d=pd.to_datetime(fut['date']); di=(d-d.min()).dt.days.to_numpy()
    st=np.unique(fut['store_nbr']); fam=np.unique(fut['family'].astype(str))
    si=np.searchsorted(st,fut['store_nbr'].to_numpy()); fi=np.searchsorted(fam,fut['family'].astype(str).to_numpy())
    out=np.zeros((16,54,33)); out[di,si,fi]=z; return out
wins=['A1','A2','A3','A4','H']
D={n:(*load(n),gb(n)) for n in wins}
for n in wins:
    F,p,y,g=D[n]; print(n,'neural',round(rm(apply(FR,F,p),y),5),'gbdt',round(rm(g,y),5))
def fit_alpha(names,l2,prior):
    a=np.zeros(33)
    for f in range(33):
        num=den=0
        for n in names:
            F,p,y,g=D[n]; nz=(np.einsum('mhs,m->hs',F[:,:,:,f],FR[f])*p); d=g[:,:,f]-nz; yy=y[:,:,f]; ok=np.isfinite(yy)
            num+=np.sum((yy-nz)[ok]*d[ok]); den+=np.sum(d[ok]**2)
        a[f]=(num+l2*prior*len(names)*1e3)/(den+l2*len(names)*1e3)
    return np.clip(a,0,0.6)
def comb(a,n):
    F,p,y,g=D[n]; nz=apply(FR,F,p); return (1-a)[None,None,:]*nz+a[None,None,:]*g
print('LOWO  neural_only  fixed_a=.2  fixed_a=.3  fitted(l2=1)  fitted(l2=10)')
rows=[]
for h in wins:
    tr=[w for w in wins if w!=h]; F,p,y,g=D[h]
    r=[rm(apply(FR,F,p),y)]
    for a in (.2,.3): r.append(rm(comb(np.full(33,a),h),y))
    for l2 in (1,10):
        gl=np.mean(fit_alpha(tr,1e9,0.25)); a=fit_alpha(tr,l2,gl); r.append(rm(comb(a,h),y))
    rows.append(r); print(h,*[f'{v:.5f}' for v in r])
print('mean',*[f'{v:.5f}' for v in np.mean(rows,0)])
