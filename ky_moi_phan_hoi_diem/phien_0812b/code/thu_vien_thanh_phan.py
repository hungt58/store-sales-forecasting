"""Thư viện thành phần có dự báo ngoài mẫu trên val1/val2/test và có bản cho kỳ chấm (kag):
submissions/cache_v10..v18 + toi_uu_v25_backtest/_tam/cachepack (cache_v19..v23, giải nén vào ~/work/cp, chỉ .npy).
Gộp seed (hậu tố _s<số>) bằng trung bình log1p. Mô hình chuyên SCHOOL chỉ dùng ở dòng SCHOOL (dòng khác lấy TB 22 nhánh).
Không có dự báo ngoài mẫu nào cho v25/Chronos trong máy."""
import os, re, glob, collections, numpy as np, pandas as pd, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from du_lieu_cua_so import load
ROOT = os.path.expanduser("~/mnt/store-sales-forecasting"); CACHE = os.path.expanduser("~/work/thu_vien.npz")
W = ["val1", "val2", "test", "kag"]
def build():
    D = load(); files = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in glob.glob(os.path.join(ROOT, "submissions/cache_v*/*.npy")) + glob.glob(os.path.expanduser("~/work/cp/cachepack/cache_v*/*.npy")):
        w, name = os.path.basename(p)[:-4].split("_", 1)
        if w in W: files[re.sub(r"_s\d+$", "", name)][w].append(p)
    sch = {w: D[w]["fam"] == "SCHOOL AND OFFICE SUPPLIES" for w in W}
    C, info = {}, []
    for name, ws in sorted(files.items()):
        if not all(w in ws for w in W): continue
        arr = {}
        for w in W:
            a = np.mean([np.load(p).astype(np.float64) for p in ws[w]], 0)
            if a.shape != (28512,): break
            if np.nanmax(a) > 25: a = np.log1p(np.clip(a, 0, None))
            a = np.nan_to_num(np.clip(a, 0, None))
            if name.startswith("SCHOOL"): a = np.where(sch[w], a, D[w]["M"].mean(0))
            arr[w] = a
        if len(arr) < 4: continue
        r = {w: float(np.sqrt(np.mean((arr[w] - D[w]["y"]) ** 2))) for w in ("val1", "val2", "test")}
        info.append(dict(ten=name, n_seed=len(ws["kag"]), **r)); C[name] = arr
    info = pd.DataFrame(info)
    ok = info[(info[["val1", "val2", "test"]].max(1) < 0.45)].ten.tolist()
    np.savez(CACHE, C=np.array({k: C[k] for k in ok}, dtype=object), info=np.array(info.to_dict("records"), dtype=object))
    return {k: C[k] for k in ok}, info
def get():
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True); return z["C"].item(), pd.DataFrame(list(z["info"]))
    return build()
if __name__ == "__main__":
    C, info = build(); print("tổng họ mô hình đủ 4 kỳ:", len(info), "| dùng được (RMSLE<0,45 cả 3 kỳ):", len(C))
    print(info.sort_values("test").head(8).round(5).to_string(index=False)); print(info.sort_values("test").tail(4).round(5).to_string(index=False))
