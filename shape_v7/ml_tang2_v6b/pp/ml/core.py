"""Lõi học máy tầng 2: đặc trưng, huấn luyện sai số (residual) và đánh giá theo kỳ.
Không gian log1p. Mục tiêu r = ly − pb (pb: dự báo gốc sạch). Dự báo cuối = pb + α·f(x)."""
import pickle, os, numpy as np, pandas as pd, lightgbm as lgb

SCH = "SCHOOL AND OFFICE SUPPLIES"
_ORDER = ["p15c", "p15b", "p16c", "p16a", "p16b", "p17m", "p17h2", "p17h1", "p17j", "val1", "val2", "test"]   # thứ tự thời gian
_KEYS = set(pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]) if os.path.exists("pp/ml/frames_ml.pkl") else set()
LABELED = [w for w in _ORDER if w in _KEYS] if os.environ.get("ML_ALLWIN", "0") == "1" else ["p16a", "p16c", "p16b", "p17h2", "p17h1", "val1", "val2", "test"]
import os
V2 = os.environ.get("ML_V2", "0") == "1"
V3 = os.environ.get("ML_V3", "0") == "1"
V2 = V2 or V3
HOLDOUT = "test"
INNER = [w for w in LABELED if w != HOLDOUT]

_Z = None
def data():
    global _Z
    if _Z is None:
        _Z = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))
    return _Z["frames"], _Z["B"]

FAM = None; CITY = None; TYPE = None
def features(f, M, B, base_col="pb"):
    global FAM, CITY, TYPE
    fr_, _ = data()
    if FAM is None:
        k = fr_["kag"][0]; FAM = {v: i for i, v in enumerate(sorted(k.family.unique()))}
        CITY = {v: i for i, v in enumerate(sorted(k.city.unique()))}; TYPE = {v: i for i, v in enumerate(sorted(k.type.unique()))}
    pb = np.maximum(f[base_col].values, 0)
    X = pd.DataFrame(index=f.index)
    X["fam"] = f.family.map(FAM).values; X["store"] = f.store_nbr.values; X["city"] = f.city.map(CITY).values
    X["stype"] = f.type.map(TYPE).values; X["cluster"] = f.cluster.values
    X["h"] = f.h.values; X["dow"] = f.dow.values; X["dom"] = f.dom.values
    X["hol_nat"] = f.hol_nat.values; X["hol_loc"] = f.hol_loc.values
    X["pb"] = pb
    for c in ("m7", "m14", "m28", "m56", "sdow_mean", "last1", "ly364"):
        X[f"pb_{c}"] = pb - f[c].values
    X["m7_m28"] = f.m7.values - f.m28.values; X["m28_m56"] = f.m28.values - f.m56.values
    X["zero56"] = f.zero56.values; X["txn28"] = f.txn28.values
    X["promo"] = np.log1p(f.onpromotion.values); X["promo28"] = np.log1p(f.promo28.values)
    X["dpromo"] = X.promo - X.promo28
    sp = f.groupby(["store_nbr", "family"]).onpromotion.transform("mean")
    X["dpromo_ser"] = np.log1p(sp.values) - X.promo28
    X["gd28"] = f.gd28.values
    X["disp"] = f.disp.values; X["neu_gbd"] = f.neu.values - f.gbd.values
    for i, b in enumerate(B):
        X[f"d_{i}"] = M[i] - pb
    # đặc trưng mức kỳ (window-level) cố ý KHÔNG đưa vào: không chuyển được sang kỳ mới
    if V2:   # vòng 2: đặc trưng HÌNH DẠNG trong chuỗi (đã trừ TB 16 ngày của chuỗi)
        key = [f.store_nbr.values, f.family.values]
        cen = lambda v: v - pd.Series(v).groupby(key).transform("mean").values
        X["pb_c"] = cen(pb)
        X["sdow_c"] = f.sdow_mean.values - f.m28.values                     # nhịp thứ 4 tuần gần nhất
        X["shape_gap"] = X.pb_c - cen(np.nan_to_num(X.sdow_c.values))        # nhịp mô hình − nhịp lịch sử
        X["ly364_c"] = cen(np.nan_to_num(f.ly364.values, nan=0.0))
        X["promo_c"] = cen(X.promo.values)
        X["neu_gbd_c"] = cen(X.neu_gbd.values); X["disp_c"] = cen(X.disp.values)
        for i in range(len(B)):
            X[f"dc_{i}"] = cen(X[f"d_{i}"].values)
        dim = f.date.dt.days_in_month.values; X["to_eom"] = dim - f.dom.values
        X["payday"] = np.isin(f.dom.values, [1, 15, 16]).astype(int) + (X.to_eom.values == 0)
    if V3:   # vòng 3: hình dạng từ lịch sử dài hơn (chỉ dữ liệu <= cutoff)
        H = hist_shape(f)
        for c_ in H.columns: X[c_] = H[c_].values
        X["trend_h"] = (f.m7.values - f.m28.values) * (f.h.values - 8.5) / 8
    if os.environ.get("ML_SHAPEX", "0") == "1":   # vòng 6: hình dạng từ mô hình hình dạng độc lập (shape_s2) làm đặc trưng
        w_ = str(f.win.iloc[0]) if "win" in f else None
        sn = np.load(f"pp/hier/out/shape_s2_{w_}.npy"); key = [f.store_nbr.values, f.family.values]
        X["shn"] = sn; X["shx"] = sn - (pb - pd.Series(pb).groupby(key).transform("mean").values)
    return X

CAT = ["fam", "store", "city", "stype", "cluster"]

def stack(ws, base_col="pb", clean_only=True):
    fr_, B = data(); Xs, ys, ws_ = [], [], []
    for w in ws:
        f, M = fr_[w]; X = features(f, M, B, base_col)
        m = f.clean.values if clean_only else np.ones(len(f), bool)
        Xs.append(X[m]); ys.append((f.ly.values - np.maximum(f[base_col].values, 0))[m]); ws_ += [w] * int(m.sum())
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), np.array(ws_)

def rmsle(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))

def fit_lgb(X, y, prm, n_rounds, drop=(), weight=None):
    cols = [c for c in X.columns if c not in drop]
    p = dict(objective="l2", learning_rate=prm.get("lr", 0.03), num_leaves=prm.get("leaves", 15),
             min_data_in_leaf=prm.get("mdl", 400), feature_fraction=prm.get("ff", 0.7), bagging_fraction=0.8, bagging_freq=1,
             lambda_l2=prm.get("l2", 10.0), max_cat_to_onehot=8, cat_smooth=prm.get("cs", 50), verbose=-1, num_threads=2, seed=prm.get("seed", 0))
    yy = np.clip(y, -prm.get("clip", 3.0), prm.get("clip", 3.0))
    ds = lgb.Dataset(X[cols], yy, weight=weight, categorical_feature=[c for c in CAT if c in cols], free_raw_data=False)
    return lgb.train(p, ds, num_boost_round=n_rounds), cols

def eval_window(model_cols, w, alpha, base_col="pb"):
    model, cols = model_cols; fr_, B = data(); f, M = fr_[w]; X = features(f, M, B, base_col)
    m = f.clean.values; pb = np.maximum(f[base_col].values, 0); y = f.ly.values
    adj = model.predict(X[cols])
    return rmsle(y[m], pb[m]), rmsle(y[m], np.maximum(pb + alpha * adj, 0)[m]), adj


_TR = None; _TX = None; _HS = {}
def hist_shape(f):
    """Nhịp thứ 8 tuần của chuỗi / của họ toàn hệ thống / giao dịch cửa hàng; hình dạng cùng kỳ năm −2. Tất cả đã căn giữa."""
    global _TR, _TX
    key_ = (f.date.min(), len(f))
    if key_ in _HS: return _HS[key_]
    if _TR is None:
        _TR = pd.read_csv("data/train.csv", parse_dates=["date"], usecols=["date", "store_nbr", "family", "sales"]); _TR["l"] = np.log1p(_TR.sales); _TR["dow"] = _TR.date.dt.dayofweek
        _TX = pd.read_csv("data/transactions.csv", parse_dates=["date"]); _TX["lt"] = np.log1p(_TX.transactions); _TX["dow"] = _TX.date.dt.dayofweek
    c = f.date.min() - pd.Timedelta(days=1); g = _TR[(_TR.date > c - pd.Timedelta(days=56)) & (_TR.date <= c)]
    out = pd.DataFrame(index=f.index); dow = f.date.dt.dayofweek.values
    s8 = g.groupby(["store_nbr", "family", "dow"]).l.mean() - g.groupby(["store_nbr", "family"]).l.mean()
    out["dow8_ser"] = pd.Series(list(zip(f.store_nbr, f.family, dow))).map(s8).fillna(0).values
    fm = g.groupby(["family", "dow"]).l.mean() - g.groupby("family").l.mean()
    out["dow8_fam"] = pd.Series(list(zip(f.family, dow))).map(fm).fillna(0).values
    t = _TX[(_TX.date > c - pd.Timedelta(days=56)) & (_TX.date <= c)]
    tm = t.groupby(["store_nbr", "dow"]).lt.mean() - t.groupby("store_nbr").lt.mean()
    out["dow8_txn"] = pd.Series(list(zip(f.store_nbr, dow))).map(tm).fillna(0).values
    l2 = _TR[["date", "store_nbr", "family", "l"]].copy(); l2["date"] = l2.date + pd.Timedelta(days=728)
    v = f[["date", "store_nbr", "family"]].merge(l2, on=["date", "store_nbr", "family"], how="left").l.fillna(0).values
    out["ly728_c"] = v - pd.Series(v).groupby([f.store_nbr.values, f.family.values]).transform("mean").values
    _HS[key_] = out; return out
