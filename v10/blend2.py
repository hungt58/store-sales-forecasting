import numpy as np, itertools
from scipy.optimize import minimize
FR=np.load('frozen_w.npy')
def load(n):
    d=np.load(f'bt/{n}.npz',allow_pickle=True); return d['F'],d['p_open'],d['truth']
def rm(z,y):
    ok=np.isfinite(y); return float(np.sqrt(np.mean((z[ok]-y[ok])**2)))
def fit_fam(Fs,ps,ys,f,prior,l2,lo=0.0):
    # Fs: list (M,H,S,Fam) ; tối ưu w trong simplex cho nhóm hàng f, đầu vào đã nhân p_open
    X=np.concatenate([ (F[:,:,:,f]*p[None]).reshape(F.shape[0],-1) for F,p in zip(Fs,ps)],1)
    y=np.concatenate([y_[:,:,f].ravel() for y_ in ys]); ok=np.isfinite(y); X=X[:,ok]; y=y[ok]
    M=X.shape[0]; G=X@X.T/len(y); b=X@y/len(y)
    fn=lambda w: w@G@w-2*w@b+l2*np.sum((w-prior)**2); gr=lambda w:2*G@w-2*b+2*l2*(w-prior)
    r=minimize(fn,prior,jac=gr,bounds=[(lo,1)]*M,constraints={'type':'eq','fun':lambda w:w.sum()-1},method='SLSQP')
    w=np.clip(r.x,0,None); return w/w.sum()
def fit_all(names,l2,shrink_to='frozen'):
    Fs,ps,ys=zip(*[load(n) for n in names]); nf=Fs[0].shape[3]
    W=np.zeros((nf,Fs[0].shape[0]))
    for f in range(nf):
        prior=FR[f] if shrink_to=='frozen' else np.full(Fs[0].shape[0],1/Fs[0].shape[0])
        W[f]=fit_fam(Fs,ps,ys,f,prior,l2)
    return W
def apply(W,F,p): return np.einsum('mhsf,fm->hsf',F,W)*p[:,:,None]
if __name__=='__main__':
    wins=['A1','A2','A3','A4','H']
    import sys
    print('window  frozen  equal',*[f'fit_l2={l}' for l in (1e-4,1e-3,1e-2)])
    for held in wins:
        tr=[w for w in wins if w!=held]; F,p,y=load(held)
        row=[rm(apply(FR,F,p),y), rm(F.mean(0)*p[:,:,None],y)]
        for l2 in (1e-4,1e-3,1e-2): row.append(rm(apply(fit_all(tr,l2),F,p),y))
        print(held,*[f'{v:.5f}' for v in row],flush=True)
