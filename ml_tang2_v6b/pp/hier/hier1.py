"""Nhánh PHÂN CẤP rẻ: dự báo trực tiếp mức cấp trên rồi hoà giải (reconcile) xuống dự báo gốc.
A_store[s,d] = TB_họ log1p(sales)   (đúng thang của RMSLE, không phải log tổng)
A_fam[f,d]   = TB_cửa hàng log1p(sales)
Mô hình LightGBM trực tiếp theo h (1..16), mẫu học = nhiều cutoff lịch sử (mỗi 7 ngày), mọi mục tiêu <= cutoff của kỳ (không rò rỉ).
Lưu pp/hier/out/agg_<level>_<win>.pkl: dự báo Â cho 16 ngày của kỳ.  Chạy: python pp/hier/hier1.py"""
import os, sys, pickle, numpy as np, pandas as pd, lightgbm as lgb
os.makedirs("pp/hier/out", exist_ok=True)
tr = pd.read_csv("data/train.csv", parse_dates=["date"], usecols=["date", "store_nbr", "family", "sales", "onpromotion"])
te = pd.read_csv("data/test.csv", parse_dates=["date"], usecols=["date", "store_nbr", "family", "onpromotion"])
st = pd.read_csv("data/stores.csv"); hol = pd.read_csv("data/holidays_events.csv", parse_dates=["date"])
tx = pd.read_csv("data/transactions.csv", parse_dates=["date"])
dates = pd.date_range("2013-01-01", "2017-08-31"); D = {d: i for i, d in enumerate(dates)}
S = sorted(tr.store_nbr.unique()); F = sorted(tr.family.unique()); si = {s: i for i, s in enumerate(S)}; fi = {f: i for i, f in enumerate(F)}
L = np.full((len(dates), len(S), len(F)), np.nan, np.float32); P = np.zeros_like(L)
for d_ in (tr, te):
    ix = (d_.date.map(D).values, d_.store_nbr.map(si).values, d_.family.map(fi).values)
    P[ix] = d_.onpromotion.values
    if "sales" in d_: L[ix] = np.log1p(d_.sales.values)
LP = np.log1p(P)
TX = np.full((len(dates), len(S)), np.nan, np.float32); TX[tx.date.map(D).values, tx.store_nbr.map(si).values] = np.log1p(tx.transactions.values)
# lễ: quốc gia / địa phương theo cửa hàng (bỏ ngày đã chuyển)
h_ = hol[hol.transferred == False]
HN = np.zeros(len(dates)); HL = np.zeros((len(dates), len(S)))
for _, r in h_.iterrows():
    if r.date not in D: continue
    if r.locale == "National": HN[D[r.date]] = 1
    else:
        m = (st.city == r.locale_name) | (st.state == r.locale_name)
        for s in st.store_nbr[m]: HL[D[r.date], si[s]] = 1
open_ = np.nansum(np.expm1(np.nan_to_num(L)), axis=2) > 0          # cửa hàng mở cửa
AS = np.nanmean(L, axis=2); AS[~open_] = np.nan                       # [ngày, cửa hàng]
LF = np.where(open_[:, :, None], L, np.nan); AF = np.nanmean(LF, axis=1)   # [ngày, họ] trên cửa hàng mở
PS = LP.mean(2); PF = LP.mean(1)

def feats(A, PR, c, H=16, txn=None, hloc=None):
    """A: [ngày, n]; c: chỉ số cutoff (ngày cuối có nhãn). Trả về DataFrame n*H dòng."""
    n = A.shape[1]; rows = []
    m7, m14, m28, m56 = (np.nanmean(A[c - k + 1:c + 1], 0) for k in (7, 14, 28, 56))
    p28 = PR[c - 27:c + 1].mean(0)
    for h in range(1, H + 1):
        t = c + h; dw = dates[t].dayofweek
        same = [t - 7 * (-(-h // 7) + k) for k in range(8)]   # 8 ngày cùng thứ gần nhất <= c
        sd4 = np.nanmean(A[same[:4]], 0); sd8 = np.nanmean(A[same], 0)
        X = dict(id=np.arange(n), h=np.full(n, h), dow=np.full(n, dw), dom=np.full(n, dates[t].day), mon=np.full(n, dates[t].month),
                 hn=np.full(n, HN[t]), last1=A[c] - m28, m7=m7 - m28, m14=m14 - m28, m56=m56 - m28, sd4=sd4 - m28, sd8=sd8 - m28,
                 ly=A[t - 364] - m28, ly2=A[t - 728] - m28 if t - 728 >= 0 else np.full(n, np.nan),
                 pr=PR[t] - p28, pr_abs=PR[t], to_eom=np.full(n, dates[t].days_in_month - dates[t].day))
        if hloc is not None: X["hl"] = hloc[t]
        if txn is not None:
            X["tx_sd4"] = np.nanmean(txn[same[:4]], 0) - np.nanmean(txn[c - 27:c + 1], 0)
        X["base"] = m28; X["y"] = A[t] - m28 if t < len(A) else np.nan; X["t"] = np.full(n, t)
        rows.append(pd.DataFrame(X))
    return pd.concat(rows, ignore_index=True)

PRM = dict(objective="l2", learning_rate=0.03, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=2, seed=0)
def run(level, cut_date, start="2014-01-15", rounds=600):
    A, PR, txn, hloc = (AS, PS, TX, HL) if level == "store" else (AF, PF, None, None)
    c = D[pd.Timestamp(cut_date)]
    hist = [D[d] for d in pd.date_range(start, dates[c - 16], freq="7D")] + [D[d] for d in pd.date_range(pd.Timestamp(start) + pd.Timedelta(days=3), dates[c - 16], freq="7D")]
    T = pd.concat([feats(A, PR, k, txn=txn, hloc=hloc) for k in hist], ignore_index=True); T = T[np.isfinite(T.y)]
    cols = [x for x in T.columns if x not in ("y", "t", "base")]
    mdl = lgb.train(PRM, lgb.Dataset(T[cols], T.y, categorical_feature=["id"]), rounds)
    E = feats(A, PR, c, txn=txn, hloc=hloc); E["pred"] = E.base + mdl.predict(E[cols])
    E["date"] = dates[E.t.values]; E["key"] = [S[i] if level == "store" else F[i] for i in E.id]
    return E[["date", "key", "h", "pred", "base"]]

CUTS = dict(p15b="2015-08-15", p16c="2016-07-14", p16a="2016-07-30", p16b="2016-08-15", p17h2="2017-04-18", p17h1="2017-05-30",
            val1="2017-06-28", val2="2017-07-14", test="2017-07-30", kag="2017-08-15")
if __name__ == "__main__":
    for level in ("store", "fam"):
        for w, c in CUTS.items():
            fn = f"pp/hier/out/agg_{level}_{w}.pkl"
            if os.path.exists(fn): continue
            E = run(level, c); E.to_pickle(fn); print(level, w, len(E), flush=True)
