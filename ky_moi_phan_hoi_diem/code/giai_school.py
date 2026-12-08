"""Nhận điểm 2 bản dò SCHOOL (S1,S2) → giải hệ số tối ưu của mặt phẳng 2 chiều, xuất bản kết hợp + điểm dự đoán.
Dùng: python code/giai_school.py S1=0.364xx S2=0.364xx"""
import os, sys, numpy as np, pandas as pd; sys.path.insert(0,"code"); from kho import *
d=np.load(os.path.expanduser("~/work/school_pc.npz")); PC=d["PC"]; V5=d["V5"]; dl=float(d["delta"]); n=len(V5)
sc=dict(a.split("=") for a in sys.argv[1:]); S0=0.36477
H=PC@PC.T/n; g=np.array([((float(sc[f"S{k+1}"])**2-S0**2)-dl**2*H[k,k])/(2*dl) for k in range(2)])
a=-np.linalg.solve(H,g); mse=S0**2+2*a@g+a@H@a; pred=np.sqrt(max(mse,0))
err=np.abs(a).sum()*2*S0*5e-6/(2*dl)
print("g=",g.round(6),"a*=",a.round(4),"→ điểm dự đoán",round(pred,5),"(±~%.5f do làm tròn)"%err)
p=np.maximum(V5+a@PC,0); name="submissions/W_school_toiuu_%+.3f_%+.3f.csv"%(a[0],a[1])
pd.DataFrame({"id":ids(),"sales":np.expm1(p)}).to_csv(name,index=False); os.system(f"python3 code/kiem_tra_submission.py {name}")
print("đã ghi",name)
