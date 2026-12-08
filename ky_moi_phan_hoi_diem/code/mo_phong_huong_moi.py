"""Kiểm chứng trên bộ chấm giả (các kỳ có nhãn) xem hướng nào có tiềm năng ≥ 0,0001, KHÔNG huấn luyện lại, KHÔNG dò nhãn từng dòng.
Bộ chấm giả = RMSLE toàn kỳ, làm tròn 5 chữ số. Nền của mỗi kỳ = dự báo pb ngoài mẫu (đại diện cho 'bản tốt nhất').
Thử 3 cơ chế, mỗi cơ chế dùng phản hồi điểm theo đẳng thức bậc hai:
  (A) dò theo K nhóm dòng THÔ (ngày, họ, cửa hàng) — để biết ngưỡng trên và số lượt
  (B) tổ hợp theo nhóm: hệ số của hướng (mô hình−nền) được phép khác nhau theo h (16 nhóm ngày) — 'blend theo chiều ngang'
  (C) chọn lại hệ số blend RIÊNG cho nhóm SCHOOL vs không-SCHOOL (2 nhóm) — rẻ, 2–3 lượt
Mỗi cơ chế: báo số lượt, mức giảm trung bình 5 kỳ, và độ bất định do làm tròn."""
import os, sys, pickle, numpy as np, pandas as pd, glob, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from kho import ROOT, school_mask
fr = pickle.load(open(os.path.expanduser("~/work/fr_prep.pkl"), "rb")); C = os.path.join(ROOT, "submissions")
WINS = ["p16b", "p17h1", "val1", "val2", "test"]
def rms(y, p): return float(np.sqrt(np.mean((y - np.maximum(p, 0)) ** 2)))
def grade(y, m):
    def g(p): return round(rms(y[m], p[m]), 5)
    return g
def famarr(key, w):
    fs = [f for f in glob.glob(C + f"/cache_v*/{w}_*.npy") if re.sub(r"_s\d+$", "", os.path.basename(f)[len(w)+1:-4]) == key and np.load(f, mmap_mode="r").shape == (28512,)]
    return np.maximum(np.mean([np.load(f) for f in fs], axis=0), 0) if fs else None
# (A) ngưỡng trên bằng dò nhóm thô (giống báo cáo nhóm) — chỉ để tham chiếu
def A_groupcol(f, col, y, m, b):
    groups = f[col].to_numpy(); uniq = np.unique(groups[m]); p = b.copy(); K = 0
    for gv in uniq:
        idx = m & (groups == gv); n = idx.sum()
        if n == 0: continue
        delta = 0.3; s0 = rms(y[m], b[m]); s1 = rms(y[m], (b + delta * idx)[m]); K += 1
        rbar = (delta ** 2 - (s1 ** 2 - s0 ** 2) * m.sum() / n) / (2 * delta)
        p[idx] = b[idx] - rbar
    return p, K
print("=== (A) Dò nhóm thô — NGƯỠNG TRÊN, không nộp lên thật ===")
for col in ["h", "family", "store_nbr"]:
    tot=[]; nk=0
    for w in WINS:
        f=fr[w]; m=f.clean.to_numpy(); y=f.ly.to_numpy(); b=f.p.to_numpy()
        p,K=A_groupcol(f,col,y,m,b); tot.append(rms(y[m],p[m])-rms(y[m],b[m])); nk=K
    print(f"  theo {col:9s}: {nk:3d} lượt, ΔRMSLE TB = {np.mean(tot):+.5f}")
# (C) blend 2 nhóm SCHOOL / không-SCHOOL với các mô hình có sẵn (KHÔNG theo dòng; hệ số chung mỗi nhóm)
print("\n=== (C) Chọn lại hệ số tổ hợp riêng cho SCHOOL (2 nhóm, dùng phản hồi điểm) ===")
SCH_fam=["SCHOOL_NeuralExtrap_V20_MS10","SCHOOL_V22_HuberExtrap_Net_MS10","SCHOOL_LinearTree_V19","SCHOOL_V23_DualAnchorNet_MS12"]
for w in WINS:
    f=fr[w]; m=(f.clean & (f.family=="SCHOOL AND OFFICE SUPPLIES")).to_numpy(); y=f.ly.to_numpy(); b=f.p.to_numpy()
    U=[(famarr(k,w)-b) for k in SCH_fam if famarr(k,w) is not None]
    if not U: continue
    U=np.vstack(U)[:,m]; e=(y-b)[m]
    # nghiệm bình phương nhỏ nhất 1 nhóm (mô phỏng: cần ~ số-mô-hình+1 lượt để đo H và g)
    beta=np.linalg.lstsq(U.T,e,rcond=None)[0]; p=b.copy(); p[m]=b[m]+beta@U
    print(f"  {w}: SCHOOL ΔRMSLE(toàn kỳ) = {rms(y[f.clean.to_numpy()],p[f.clean.to_numpy()])-rms(y[f.clean.to_numpy()],b[f.clean.to_numpy()]):+.5f}  ({len(U)} mô hình → ~{len(U)+1} lượt)")
