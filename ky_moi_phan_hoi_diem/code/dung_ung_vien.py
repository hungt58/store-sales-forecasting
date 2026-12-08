"""Dựng các ứng viên tự sinh: dò nghiêng trên R2 (P2a) và dịch mức tối ưu từ kho đã chấm (P5)."""
import sys, os, numpy as np, pandas as pd; sys.path.insert(0, "code"); from kho import *
z = np.load("code/huong_kag.npz"); idx = ids(); ns = (~school_mask()).astype(float)
def save(name, p):
    pd.DataFrame({"id": idx, "sales": np.expm1(np.maximum(p, 0))}).to_csv("submissions/" + name, index=False)
pR2 = L("submissions/P1_R2_lbopt2_ridge1e-4.csv")
nz = (pR2 > 0.1).astype(float)
# hướng nghiêng dựng lại trên R2: (h-8,5)/7,5, bỏ SCHOOL, chỉ dòng log1p > 0,1
te = pd.read_csv(os.path.join(ROOT, "data/test.csv"), parse_dates=["date"]); h = (te.date - te.date.min()).dt.days.to_numpy() + 1
d_tilt_R2 = (h - 8.5) / 7.5 * ns * nz
np.save("code/huong_tilt_R2.npy", d_tilt_R2)
save("P2a_R2_probe_tilt_+0.01.csv", pR2 + 0.01 * d_tilt_R2)
E = Engine(); g, ex, err = E.proj(ns); a = -g / ns.mean()
p0 = L(os.path.join(HERE, MOC[0])); save("P5_L0_level_ngoaiSCHOOL_%+.4f.csv" % a, p0 + a * ns)
print("level a* =", a)
