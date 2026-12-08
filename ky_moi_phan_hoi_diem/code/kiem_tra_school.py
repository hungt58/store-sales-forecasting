import os, sys, pickle, numpy as np, glob, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from kho import ROOT
fr=pickle.load(open(os.path.expanduser("~/work/fr_prep.pkl"),"rb")); C=os.path.join(ROOT,"submissions")
SCH=["SCHOOL_NeuralExtrap_V20_MS10","SCHOOL_V22_HuberExtrap_Net_MS10","SCHOOL_LinearTree_V19","SCHOOL_V23_DualAnchorNet_MS12","SCHOOL_V23_PromoDeltaRidge","SCHOOL_NeuralExtrap_V20"]
def arr(key,w):
    fs=[f for f in glob.glob(C+f"/cache_v*/{w}_*.npy") if re.sub(r"_s\d+$","",os.path.basename(f)[len(w)+1:-4])==key]
    return np.maximum(np.mean([np.load(f) for f in fs],0),0) if fs else None
def rms(y,p): return float(np.sqrt(np.mean((y-np.maximum(p,0))**2)))
def mats(w,fams):
    f=fr[w]; ms=(f.clean&(f.family=="SCHOOL AND OFFICE SUPPLIES")).to_numpy(); b=f.p.to_numpy()
    U=np.vstack([arr(k,w)-b for k in fams])[:,ms]; e=(f.ly.to_numpy()-b)[ms]; return U,e,ms,f
def fwd(train,w,fams,lam):
    A=sum(mats(t,fams)[0]@mats(t,fams)[0].T for t in train); v=sum(mats(t,fams)[0]@mats(t,fams)[1] for t in train); n=sum(mats(t,fams)[0].shape[1] for t in train)
    beta=np.linalg.solve(A/n+lam*np.eye(len(fams)),v/n)
    U,e,ms,f=mats(w,fams); b=f.p.to_numpy(); cl=f.clean.to_numpy(); y=f.ly.to_numpy(); p=b.copy(); p[ms]=b[ms]+beta@U
    return rms(y[cl],p[cl])-rms(y[cl],b[cl]), beta
print("Forward SCHOOL blend (ΔRMSLE toàn kỳ, tập sạch). Chỉ có val1,val2,test.")
for fams in (SCH, SCH[:4], SCH[:2]):
    print(f"\n{len(fams)} mô hình SCHOOL:")
    for lam in (0.02,0.1,0.5):
        d1,_=fwd(["val1"],"val2",fams,lam); d2,b=fwd(["val1","val2"],"test",fams,lam)
        print(f"  λ={lam}: val2={d1:+.5f}  test={d2:+.5f}  TB={(d1+d2)/2:+.5f}")
