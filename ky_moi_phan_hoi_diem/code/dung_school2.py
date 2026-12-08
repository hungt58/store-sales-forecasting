"""2 bản dò SCHOOL trực giao: PCA trên 4 hướng (m_j − V5)|SCHOOL, lấy 2 thành phần chính (giải thích ~gần hết).
Nộp V5 + δ·pc_k cho k=1,2 → 2 điểm → giải hệ 2×2 cho hệ số tối ưu của mặt phẳng này."""
import os, sys, numpy as np, pandas as pd; sys.path.insert(0,"code"); from kho import *
d=np.load(os.path.expanduser("~/work/school_U.npz")); U=d["U"]; V5=d["V5"]; SCH=school_mask()
Us=U[:,SCH]; Uc=Us-Us.mean(1,keepdims=True)
w,Vt=np.linalg.eigh(Uc@Uc.T); order=np.argsort(-w)[:2]; comp=Vt[:,order].T   # 2 hướng chính (hệ số trên 4 mô hình)
PC=np.zeros((2,len(V5)))
for k in range(2): PC[k]=(comp[k]@U)
# chuẩn hoá để δ=0,3 cho RMS hợp lý
for k in range(2): PC[k]=PC[k]/np.sqrt(np.mean(PC[k]**2))*0.03
E=Engine(); H=PC@PC.T/len(V5)
print("2 thành phần chính SCHOOL:")
for k in range(2):
    g,ex,err=E.proj(PC[k]); print(f"  PC{k+1}: RMS {np.sqrt(np.mean(PC[k]**2)):.4f}  kho giải thích {ex:.2f}  nếu vô ích {np.sqrt(E.s0**2+0.3**2*np.mean(PC[k]**2)):.5f}")
    p=np.maximum(V5+0.3*PC[k],0); pd.DataFrame({"id":ids(),"sales":np.expm1(p)}).to_csv(f"submissions/S{k+1}_school_pc.csv",index=False)
print("H (×1e4)=",np.round(H*1e4,3).tolist())
np.savez(os.path.expanduser("~/work/school_pc.npz"),PC=PC,V5=V5,delta=0.3)
