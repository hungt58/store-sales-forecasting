"""Bộ dữ liệu cho nghiên cứu hậu xử lý (post-processing) của bản mốc 0,36634.

Tạo pp/frames.pkl gồm 6 kỳ: p16a, p16b, val1, val2, test (có nhãn) và kag (không nhãn).
Mỗi kỳ có dự đoán baseline NGOÀI MẪU theo đúng công thức bản 0,36634:
  - ngoài SCHOOL: blend H2 (22 nhánh, l2 = 0,05) fit trên {p16a, val1, val2, test} trừ chính kỳ đó
  - SCHOOL:       blend H2 fit trên {val1, val2, test} trừ chính kỳ đó
  - d28: lp' = lp − 0,10·gd (nền 28 ngày trước cutoff), bỏ SCHOOL
Với kag, công thức trên cho đúng bản 0,36634 (kiểm tra so với file đã nộp).
Kèm đặc trưng chỉ dùng thông tin <= cutoff của từng kỳ (không rò rỉ).
Chạy từ thư mục gốc dự án: python pp/pp_data.py
"""
import pickle, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
import blendlab as bl
from br import DATA, B

SCH = "SCHOOL AND OFFICE SUPPLIES"; K = ["date", "store_nbr", "family"]
NEU = [b.startswith("Neural_") for b in B]
WINS = ["p16a", "p16b", "val1", "val2", "test"]

def add_cache_window(tag):
    r = f"submissions/cache_{tag}"; meta = pd.read_csv(f"{r}/{tag}_meta.csv"); z = np.load(f"{r}/{tag}_M22.npz")
    M = np.vstack([z[b] for b in B]).astype(np.float64)
    d = meta.copy(); d["date"] = pd.to_datetime(d.date); d["h"] = (d.date - d.date.min()).dt.days + 1; d["ly"] = np.log1p(d.sales)
    d["disp"] = M.std(0); d["neu"] = M[NEU].mean(0); d["gbd"] = M[[not x for x in NEU]].mean(0); d["win"] = tag; d["lp"] = 0.0
    DATA[tag] = (d, M)

import os
EXTRA = [t for t in ("p16c", "p17h1", "p17h2", "p15b", "p15c", "p17j", "p17m") if os.path.exists(f"submissions/cache_{t}/{t}_M22.npz")]
for t in ("p16a", "p16b") + tuple(EXTRA):
    add_cache_window(t)
P, D, _ = pickle.load(open("repro_cache.pkl", "rb"))
dk = D["kag"].copy(); dk["date"] = pd.to_datetime(dk.date); dk["store_nbr"] = dk.store_nbr.astype(int)
Mk = np.vstack([np.asarray(P["kag"][b], dtype=np.float64) for b in B]); dk["h"] = (dk.date - dk.date.min()).dt.days + 1
dk["disp"] = Mk.std(0); dk["neu"] = Mk[NEU].mean(0); dk["gbd"] = Mk[[not x for x in NEU]].mean(0); dk["win"] = "kag"
dk["ly"] = np.nan; dk["sales"] = np.nan; dk["lp"] = 0.0
DATA["kag"] = (dk, Mk)

tr = pd.read_csv("data/train.csv", parse_dates=["date"], usecols=["date", "store_nbr", "family", "sales", "onpromotion"])
tr["l"] = np.log1p(tr.sales)
stores = pd.read_csv("data/stores.csv")
hol = pd.read_csv("data/holidays_events.csv", parse_dates=["date"])
hol = hol[(hol.transferred == False) & (hol.type != "Work Day")]
txn = pd.read_csv("data/transactions.csv", parse_dates=["date"])

def history_features(d, cutoff):
    """Đặc trưng lịch sử của từng chuỗi, chỉ dùng train <= cutoff."""
    c = pd.Timestamp(cutoff)
    out = d[K].copy()
    g = tr[(tr.date > c - pd.Timedelta(days=56)) & (tr.date <= c)]
    for L in (7, 14, 28, 56):
        m = g[g.date > c - pd.Timedelta(days=L)].groupby(["store_nbr", "family"]).l.mean().rename(f"m{L}")
        out = out.merge(m.reset_index(), on=["store_nbr", "family"], how="left")
    z = g.groupby(["store_nbr", "family"]).sales.apply(lambda s: float((s == 0).mean())).rename("zero56")
    out = out.merge(z.reset_index(), on=["store_nbr", "family"], how="left")
    last = g[g.date == c][["store_nbr", "family", "l"]].rename(columns={"l": "last1"})
    out = out.merge(last, on=["store_nbr", "family"], how="left")
    pr = g[g.date > c - pd.Timedelta(days=28)].groupby(["store_nbr", "family"]).onpromotion.mean().rename("promo28")
    out = out.merge(pr.reset_index(), on=["store_nbr", "family"], how="left")
    # cùng thứ trong tuần: TB log1p 4 ngày cùng thứ trong 28 ngày gần nhất (bền vững hơn: trung vị)
    g28 = g[g.date > c - pd.Timedelta(days=28)].copy(); g28["dow"] = g28.date.dt.dayofweek
    sd = g28.groupby(["store_nbr", "family", "dow"]).l.agg(sdow_mean="mean", sdow_med="median").reset_index()
    out["dow"] = out.date.dt.dayofweek
    out = out.merge(sd, on=["store_nbr", "family", "dow"], how="left")
    # năm trước cùng ngày (364 ngày, giữ thứ)
    ly = tr[["date", "store_nbr", "family", "l"]].copy(); ly["date"] = ly.date + pd.Timedelta(days=364)
    out = out.merge(ly.rename(columns={"l": "ly364"}), on=K, how="left")
    # giao dịch cửa hàng 28 ngày (log)
    t = txn[(txn.date > c - pd.Timedelta(days=28)) & (txn.date <= c)].groupby("store_nbr").transactions.mean()
    out["txn28"] = np.log1p(out.store_nbr.map(t)).fillna(0)
    return out.drop(columns=K + ["dow"])

frames = {}
for w in WINS + EXTRA + ["kag"]:
    d, M = DATA[w]
    others = [x for x in ("p16a", "val1", "val2", "test") if x != w]
    sch_ws = [x for x in ("val1", "val2", "test") if x != w]
    pA = bl.predict(bl.fit(tuple(others)), w)
    pS = bl.predict(bl.fit(tuple(sch_ws)), w)
    s = (d.family == SCH).to_numpy()
    p0 = np.where(s, pS, pA)                                   # blend trước d28
    f = d[K + ["h", "onpromotion", "ly", "sales"]].copy(); f["store_nbr"] = f.store_nbr.astype(int)
    f["win"] = w; f["p0"] = p0; f["disp"] = d.disp.values; f["neu"] = d.neu.values; f["gbd"] = d.gbd.values
    f["dow"] = f.date.dt.dayofweek; f["dom"] = f.date.dt.day
    cutoff = f.date.min() - pd.Timedelta(days=1)
    f = pd.concat([f.reset_index(drop=True), history_features(f, cutoff).reset_index(drop=True)], axis=1)
    # d28 (a = 0,10) giống hệt make_amp28.adjust
    f["pm"] = f.groupby(["store_nbr", "family"]).p0.transform("mean"); f["g28"] = f.m28 - f.pm
    f["gd28"] = f.g28 - f.groupby("family").g28.transform("mean")
    f["p"] = np.where(s, f.p0, f.p0 - 0.10 * f.gd28)
    f = f.merge(stores, on="store_nbr", how="left")
    # ngày lễ áp dụng cho cửa hàng
    nat = set(hol[hol.locale == "National"].date)
    reg = set(zip(hol[hol.locale == "Regional"].date, hol[hol.locale == "Regional"].locale_name))
    loc = set(zip(hol[hol.locale == "Local"].date, hol[hol.locale == "Local"].locale_name))
    f["hol_nat"] = f.date.isin(nat).astype(int)
    f["hol_loc"] = [int((a, b) in reg or (a, c_) in loc) for a, b, c_ in zip(f.date, f.state, f.city)]
    frames[w] = (f, M)
    if w != "kag":
        y = f.ly.values; print(f"{w}: blend {np.sqrt(np.mean((y - f.p0) ** 2)):.6f} → +d28 {np.sqrt(np.mean((y - f.p) ** 2)):.6f}", flush=True)

# kiểm tra kag = bản 0,36634
REF = os.environ.get("REF_SUB", "inputs/submission_v18d_H2_amp28_p16_non_school.csv")
fk = frames["kag"][0]; ref = pd.read_csv(REF, float_precision="round_trip")
ids = D["kag"]["id"].values; fk["id"] = ids
r = fk[["id", "p", "family"]].merge(ref, on="id")
pk = np.clip(np.expm1(np.maximum(r.p, 0)), 0, None)
sm = r.family == SCH
print("kag vs 0,36634: max|Δlog1p| ngoài SCHOOL =", float(np.abs(np.log1p(pk[~sm]) - np.log1p(r.sales[~sm])).max()),
      "| SCHOOL =", float(np.abs(np.log1p(pk[sm]) - np.log1p(r.sales[sm])).max()))
pickle.dump({"frames": frames, "B": B}, open("pp/frames.pkl", "wb"))
print("đã lưu pp/frames.pkl")
