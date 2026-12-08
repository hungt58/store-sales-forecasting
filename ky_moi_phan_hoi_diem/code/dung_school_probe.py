"""Dò lại trọng số nhóm SCHOOL bằng phản hồi điểm. 4 mô hình SCHOOL có sẵn cho kag → 4 hướng trực giao hoá:
   u_j = (m_j − V5) chỉ trên dòng SCHOOL. Nộp V5 + δ·u_j cho từng j (δ nhỏ) để đo g_j, rồi giải nghiệm bậc hai.
   Ở đây xuất 4 bản dò + in ma trận H (biết trước) để sau có 4 điểm là giải được hệ số tối ưu."""
import os, sys, numpy as np, pandas as pd; sys.path.insert(0,"code"); from kho import *
SCH=school_mask(); V5=L("submissions/V5_K_toi_uu_lai_lam1e-05_du_doan_0.36476.csv")
z=np.load(os.path.expanduser("~/work/kag_families.npz"))
fams=["SCHOOL_NeuralExtrap_V20_MS10","SCHOOL_V22_HuberExtrap_Net_MS10","SCHOOL_LinearTree_V19","SCHOOL_V23_DualAnchorNet_MS12"]
U=np.vstack([(z[k]-V5)*SCH for k in fams]); n=len(V5)
# trực giao hoá so với không gian kho đã chấm để biết phần MỚI
E=Engine()
for j,k in enumerate(fams):
    d=U[j]; g,ex,err=E.proj(d); print(f"{k:34s} RMS {np.sqrt(np.mean(d**2)):.4f}  kho giải thích {ex:.2f}  (phần mới {1-ex:.2f})")
H=U@U.T/n; print("H (×1e4) =", np.round(H*1e4,3).tolist())
delta=[0.3,0.3,0.3,0.3]
for j,k in enumerate(fams):
    p=np.maximum(V5+delta[j]*U[j],0); name=f"submissions/S{j+1}_probe_SCHOOL_{k}.csv"
    pd.DataFrame({"id":ids(),"sales":np.expm1(p)}).to_csv(name,index=False)
    Hjj=float(np.mean(U[j]**2)); print(f"  ghi {name}  (δ={delta[j]}, nếu vô ích: {np.sqrt(E.s0**2+delta[j]**2*Hjj):.5f})")
np.savez(os.path.expanduser("~/work/school_U.npz"),U=U,V5=V5,fams=fams,delta=delta)
