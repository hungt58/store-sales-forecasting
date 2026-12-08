"""Dựng bản nộp 'hướng mới' từ dự báo kag có sẵn (không huấn luyện): mỗi file là dự báo thật của một họ mô hình.
Mô hình chỉ cho SCHOOL: giữ P8 ở các họ khác, thay dòng SCHOOL bằng mô hình."""
import sys, os, numpy as np, pandas as pd; sys.path.insert(0, "code"); from kho import *
z = np.load(os.path.expanduser("~/work/kag_families.npz")); SCH = school_mask()
P8 = L("submissions/P8_R5_lbopt2_robust_k1_neu_R4_khop.csv")
for code, fam in (("Q1", "SCHOOL_LinearTree_V19"), ("Q2", "ByFamV22_HolPromo_LGBM"), ("Q3", "Global_Direct_LGBM")):
    m = z[fam]; p = np.where(SCH, m, P8) if fam.startswith("SCHOOL") else m
    name = f"submissions/{code}_huong_moi_{fam}.csv"
    pd.DataFrame({"id": ids(), "sales": np.expm1(np.maximum(p, 0))}).to_csv(name, index=False); print(name)
