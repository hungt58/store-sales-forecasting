"""Tìm 'hướng mới' trong 146 dự báo kag có sẵn (cache v9–v23, không huấn luyện lại).
Với mỗi họ mô hình (trung bình các seed):
  - lợi cục bộ: trên val1/val2/test, lợi MSE tối đa khi đi theo hướng (mô hình − nền pb), quy ra RMSLE
  - độ mới ở kag: phần của (mô hình − P8) KHÔNG nằm trong không gian các bản đã chấm (1 − giải thích)
Xếp hạng theo lợi cục bộ × độ mới; lưu bảng và mảng log1p kag của từng họ."""
import os, re, glob, pickle, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from kho import *
C = os.path.join(ROOT, "submissions")
fr = pickle.load(open(os.path.expanduser("~/work/fr_prep.pkl"), "rb"))
SCH = school_mask()
fam = {}
for f in sorted(glob.glob(C + "/cache_v*/kag_*.npy")):
    nm = os.path.basename(f)[4:-4]
    if nm in ("p_open", "oof_full_tx"): continue
    key = re.sub(r"_s\d+$", "", nm); d = os.path.dirname(f)
    if np.load(f, mmap_mode="r").shape != (28512,): continue   # bỏ mô hình cấp cửa hàng×ngày
    if all(os.path.exists(f"{d}/{w}_{nm}.npy") for w in ("val1", "val2", "test")):
        fam.setdefault(key, []).append((d, nm))
E = Engine(); P8 = E.p0; print("mốc:", E.best, E.s0, "| số họ:", len(fam))
rows, KAG = [], {}
for key, lst in fam.items():
    mask = SCH if "SCHOOL" in key else np.ones(len(SCH), bool)
    def get(w): return np.mean([np.load(f"{d}/{w}_{nm}.npy") for d, nm in lst], axis=0)
    gains, alphas = [], []
    for w in ("val1", "val2", "test"):
        f = fr[w]; b = f.p.to_numpy(); y = f.ly.to_numpy(); m = f.clean.to_numpy() & mask
        u = (np.maximum(get(w), 0) - b)[m]; e = (y - b)[m]; n = len(f)
        a = (u @ e) / (u @ u + 1e-12); gains.append((u @ e) ** 2 / (u @ u + 1e-12) / n / (2 * np.sqrt(np.mean((y - b)[f.clean] ** 2)))); alphas.append(a)
    k = np.maximum(get("kag"), 0); KAG[key] = k
    dk = (k - P8) * mask; g, ex, err = E.proj(dk)
    rows.append(dict(ho=key, so_seed=len(lst), loi_val1=gains[0], loi_val2=gains[1], loi_test=gains[2], loi_min=min(gains),
                     a_val1=alphas[0], a_val2=alphas[1], a_test=alphas[2], kag_rms_khac_P8=float(np.sqrt(np.mean(dk ** 2))), kag_giai_thich=ex))
R = pd.DataFrame(rows)
R["dau_on_dinh"] = (np.sign(R[["a_val1", "a_val2", "a_test"]]).nunique(axis=1) == 1)
R["diem_uu_tien"] = R.loi_min * (1 - R.kag_giai_thich.clip(0, 1)) * R.dau_on_dinh
R = R.sort_values("diem_uu_tien", ascending=False)
R.to_csv(os.path.join(HERE, "huong_moi_xep_hang.csv"), index=False)
np.savez(os.path.expanduser("~/work/kag_families.npz"), **{k.replace("/", "_"): v for k, v in KAG.items()})
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(R.head(20).round(6).to_string(index=False))
