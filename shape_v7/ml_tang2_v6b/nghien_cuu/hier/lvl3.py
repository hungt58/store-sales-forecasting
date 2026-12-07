"""Mô hình MỨC độc lập: dự báo trực tiếp TB log1p(sales) của 16 ngày sau mốc cắt, cho từng chuỗi cửa hàng×họ.
Mẫu học = mốc cắt cuốn chiếu mỗi 7 ngày (+ lệch 3 ngày) từ 2014-01, mục tiêu kết thúc <= mốc cắt của kỳ đánh giá (không chồng nhãn).
Lưu pp/hier/out/lvl_<win>.pkl (store_nbr, family, lvl_hat).   Chạy: python pp/hier/lvl1.py [tag]"""
import os, sys, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, "pp/hier"); import hier1 as H          # nạp bảng L[ngày, cửa hàng, họ], LP, TX, HN, HL, open_
L, LP, TX, HN, HL, OPEN, dates, D, S, F = H.L, H.LP, H.TX, H.HN, H.HL, H.open_, H.dates, H.D, H.S, H.F
st = pd.read_csv("data/stores.csv").set_index("store_nbr").loc[S]
nS, nF = len(S), len(F)
AS = np.nanmean(L, axis=2); AS[~OPEN] = np.nan
def nm(a, b, X=L): return np.nanmean(X[max(a, 0):b + 1], axis=0)

def feats(c, with_y=True):
    m = {k: nm(c - k + 1, c) for k in (7, 14, 28, 56, 112, 364)}
    z28 = np.nanmean(L[c - 27:c + 1] == 0, axis=0); z112 = np.nanmean(L[c - 111:c + 1] == 0, axis=0)
    ly16 = nm(c + 1 - 364, c + 16 - 364); lypre = nm(c - 27 - 364, c - 364); ly2_16 = nm(c + 1 - 728, c + 16 - 728); ly2pre = nm(c - 27 - 728, c - 728)
    pf = LP[c + 1:c + 17].mean(0); pp28 = LP[c - 27:c + 1].mean(0); pfr = (LP[c + 1:c + 17] > 0).mean(0)
    s7 = np.nanmean(AS[c - 6:c + 1], 0) - np.nanmean(AS[c - 27:c + 1], 0); s28_112 = np.nanmean(AS[c - 27:c + 1], 0) - np.nanmean(AS[c - 111:c + 1], 0)
    t7 = np.nanmean(TX[c - 6:c + 1], 0) - np.nanmean(TX[c - 27:c + 1], 0)
    fam7 = np.nanmean(m[7] - m[28], axis=0)
    st_season = np.nanmean(ly16 - lypre, axis=1); fam_season = np.nanmean(ly16 - lypre, axis=0)
    st_season2 = np.nanmean(ly2_16 - ly2pre, axis=1); fam_season2 = np.nanmean(ly2_16 - ly2pre, axis=0)                      # thay đổi ngắn hạn của họ (toàn hệ thống)
    nhol = HN[c + 1:c + 17].sum(); lhol = HL[c + 1:c + 17].sum(0)
    lastw = nm(c - 6, c) - nm(c - 13, c - 7)
    seg = np.nan_to_num(L[c - 55:c + 1], nan=0.0); ew = {}
    for hl in (3, 7, 14):
        wts = 0.5 ** (np.arange(56)[::-1] / hl); ew[hl] = np.tensordot(wts, seg, axes=(0, 0)) / wts.sum()
    # mức cùng thứ cho đúng thành phần thứ của 16 ngày tới (8 tuần gần nhất)
    dw = [dates[c + 1 + i].dayofweek for i in range(16)]
    sd = np.mean([np.nanmean(L[[c - ((c - (c + 1 + i)) % 7) - 7 * k if False else (c + 1 + i) - 7 * (-(-(i + 1) // 7) + k) for k in range(8)]], 0) for i in range(16)], 0)
    g = lambda a: np.broadcast_to(a, (nS, nF))
    X = dict(store=g(np.arange(nS)[:, None]), fam=g(np.arange(nF)[None, :]), stype=g(st.type.astype("category").cat.codes.values[:, None]),
             cluster=g(st.cluster.values[:, None]), m28=m[28], d7=m[7] - m[28], d14=m[14] - m[28], d56=m[56] - m[28], d112=m[112] - m[28], d364=m[364] - m[28],
             z28=z28, z112=z112, ly_season=ly16 - lypre, ly2_season=ly2_16 - ly2pre, ly16=ly16 - m[28], lastw=lastw, ew3=ew[3] - m[28], ew7=ew[7] - m[28], ew14=ew[14] - m[28], sd8=sd - m[28],
             pf=pf, dpf=pf - pp28, pfr=pfr, s7=g(s7[:, None]), s28_112=g(s28_112[:, None]), t7=g(t7[:, None]), fam7=g(fam7[None, :]), st_season=g(st_season[:, None]), fam_season=g(fam_season[None, :]), st_season2=g(st_season2[:, None]), fam_season2=g(fam_season2[None, :]),
             nhol=g(np.array(nhol)), lhol=g(lhol[:, None]))
    X = pd.DataFrame({k: np.asarray(v, dtype=np.float32).ravel() for k, v in X.items()})
    op = OPEN[c + 1:c + 17].mean(0) if c + 16 < len(OPEN) else np.ones(nS)
    X["ok"] = (g(op[:, None]).ravel() > 0.9) & np.isfinite(X.m28.values) & (OPEN[c - 27:c + 1].mean(0)[:, None].repeat(nF, 1).ravel() > 0.9)
    if with_y: X["y"] = (nm(c + 1, c + 16) - m[28]).ravel()
    X["c"] = c; return X

PRM = dict(objective="l2", learning_rate=0.02, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=2, seed=0)
CAT = ["store", "fam", "stype", "cluster"]
_T = {}
def train_rows(cmax):
    cs = [D[d] for o in ("2014-01-08", "2014-01-09", "2014-01-11", "2014-01-13") for d in pd.date_range(o, dates[cmax - 16], freq="7D")]
    parts = []
    for k in cs:
        if k not in _T: _T[k] = feats(k)
        parts.append(_T[k])
    T = pd.concat(parts, ignore_index=True); return T[T.ok & np.isfinite(T.y)]

def run(cut, rounds=1500, seed=0):
    c = D[pd.Timestamp(cut)]; T = train_rows(c); cols = [x for x in T.columns if x not in ("y", "c", "ok")]
    mdl = lgb.train(dict(PRM, seed=seed), lgb.Dataset(T[cols], T.y, categorical_feature=CAT), rounds)
    E = feats(c, with_y=False); E["lvl_hat"] = E.m28 + mdl.predict(E[cols])
    E["store_nbr"] = np.repeat(S, nF); E["family"] = np.tile(F, nS)
    return E[["store_nbr", "family", "lvl_hat", "m28"]], len(T), mdl, cols

if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "v1"
    for w, cut in H.CUTS.items():
        fn = f"pp/hier/out/lvl_{tag}_{w}.pkl"
        if os.path.exists(fn): continue
        E, n, mdl, cols = run(cut); E.to_pickle(fn); print(w, "train rows", n, flush=True)
        if w == "kag":
            imp = pd.Series(mdl.feature_importance("gain"), index=cols).sort_values(ascending=False); print((imp / imp.sum()).round(3).head(15).to_string())
