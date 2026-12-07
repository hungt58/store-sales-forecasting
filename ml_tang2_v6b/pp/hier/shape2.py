"""Mô hình HÌNH DẠNG độc lập: dự báo trực tiếp ly[t] − TB16(ly) (hình dạng trong 16 ngày, đã căn giữa theo chuỗi) từ lịch sử,
học trên ~100–170 mốc cắt cuốn chiếu (mỗi 14 ngày, 2 độ lệch). Không cần 22 nhánh ở các mốc cắt này.
4 mô hình theo mốc kiểm soát: m15 (≤2015-08-15) cho p15b; m16 (≤2016-07-14) cho p16c/p16a/p16b; m17 (≤2017-04-18) cho p17h2…test; mk (≤2017-08-15) cho kag.
Mục tiêu học luôn kết thúc <= mốc kiểm soát (không chồng nhãn với kỳ đánh giá). Lưu pp/hier/out/shape_<tag>_<win>.npy theo thứ tự frames_ml."""
import os, sys, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, "pp/hier"); import hier1 as H
L, LP, HN, HL, OPEN, dates, D, S, F = H.L, H.LP, H.HN, H.HL, H.OPEN if hasattr(H, "OPEN") else H.open_, H.dates, H.D, H.S, H.F
nS, nF = len(S), len(F)
AS = np.nanmean(L, axis=2); AS[~OPEN] = np.nan; AF = np.nanmean(np.where(OPEN[:, :, None], L, np.nan), axis=1)

def prof(A, c, t, weeks):
    """Nhịp thứ lịch sử tại ngày đích t: TB A ở các ngày cùng thứ trong `weeks` tuần trước c, trừ TB toàn bộ khoảng đó."""
    h = t - c; same = [t - 7 * (-(-h // 7) + k) for k in range(weeks)]
    return np.nanmean(A[same], 0) - np.nanmean(A[c - 7 * weeks + 1:c + 1], 0)

def feats(c, with_y=True):
    T = np.arange(c + 1, c + 17); m7 = np.nanmean(L[c - 6:c + 1], 0); m14 = np.nanmean(L[c - 13:c + 1], 0)
    m28 = np.nanmean(L[c - 27:c + 1], 0); m56 = np.nanmean(L[c - 55:c + 1], 0); z28 = np.nanmean(L[c - 27:c + 1] == 0, 0)
    lyw = np.nanmean(L[T - 364], 0); ly2w = np.nanmean(L[T - 728], 0) if c - 728 > 0 else np.full((nS, nF), np.nan)
    lpm = LP[T].mean(0); hnm = HN[T].mean(); hlm = HL[T].mean(0)
    ym = np.nanmean(L[T], 0) if with_y else None
    g = lambda a: np.broadcast_to(a, (nS, nF)); rows = []
    for t in T:
        h = t - c
        X = dict(store=g(np.arange(nS)[:, None]), fam=g(np.arange(nF)[None, :]), h=g(np.array(h)), dow=g(np.array(dates[t].dayofweek)),
                 dom=g(np.array(dates[t].day)), to_eom=g(np.array(dates[t].days_in_month - dates[t].day)),
                 hn=g(np.array(HN[t] - hnm)), hl=g((HL[t] - hlm)[:, None]),
                 p4=prof(L, c, t, 4), p8=prof(L, c, t, 8), p26=prof(L, c, t, 26), p52=prof(L, c, t, 52),
                 ps8=g(prof(AS, c, t, 8)[:, None]), pf8=g(prof(AF, c, t, 8)[None, :]),
                 ly=L[t - 364] - lyw, ly2=(L[t - 728] - ly2w) if c - 728 > 0 else np.full((nS, nF), np.nan),
                 pr=LP[t] - lpm, pr_abs=LP[t], tr1=(m7 - m28) * (h - 8.5) / 8, tr2=(m14 - m56) * (h - 8.5) / 8, m28=m28, z28=z28)
        if with_y: X["y"] = L[t] - ym
        rows.append(pd.DataFrame({k: np.asarray(v, np.float32).ravel() for k, v in X.items()}))
    Z = pd.concat(rows, ignore_index=True)
    ok = (OPEN[c - 27:c + 1].mean(0) > 0.9)[:, None].repeat(nF, 1).ravel()
    if with_y: ok = ok & (OPEN[T].mean(0) > 0.99)[:, None].repeat(nF, 1).ravel()
    Z["ok"] = np.tile(ok, 16); return Z

PRM = dict(objective="l2", learning_rate=0.05, num_leaves=127, min_data_in_leaf=500, feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1,
           lambda_l2=10, verbose=-1, num_threads=2, seed=0, max_bin=127)
CAT = ["store", "fam"]
CHK = dict(m15="2015-08-15", m16="2016-07-14", m17="2017-04-18", mk="2017-08-15", m16a="2016-07-30", m16b="2016-08-15", m17h1="2017-05-30", mv1="2017-06-28", mv2="2017-07-14", mte="2017-07-30")
USE = dict(p15b="m15", p16c="m16", p16a="m16a", p16b="m16b", p17h2="m17", p17h1="m17h1", val1="mv1", val2="mv2", test="mte", kag="mk")

def train(chk, rounds=600, step="14D"):
    c = D[pd.Timestamp(CHK[chk])]
    cs = [D[d] for o in ("2014-01-08", "2014-01-15") for d in pd.date_range(o, dates[c - 16], freq=step)]
    T = pd.concat([feats(k) for k in cs], ignore_index=True); T = T[T.ok & np.isfinite(T.y)]
    cols = [x for x in T.columns if x not in ("y", "ok")]
    print(chk, "mẫu", len(T), flush=True)
    return lgb.train(PRM, lgb.Dataset(T[cols], T.y, categorical_feature=CAT), rounds), cols

if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "s1"; os.makedirs("pp/hier/out", exist_ok=True)
    fr = pickle.load(open("pp/ml/frames_ml.pkl", "rb"))["frames"]
    for chk in CHK:
        wins = [w for w, k in USE.items() if k == chk and w in fr and not os.path.exists(f"pp/hier/out/shape_{tag}_{w}.npy")]
        if not wins: continue
        mdl, cols = train(chk)
        for w in wins:
            f = fr[w][0].reset_index(drop=True); c = D[f.date.min() - pd.Timedelta(days=1)]
            E = feats(c, with_y=False); pred = mdl.predict(E[cols])
            E = pd.DataFrame({"date": np.repeat(dates[c + 1:c + 17], nS * nF), "store_nbr": np.tile(np.repeat(S, nF), 16), "family": np.tile(np.tile(F, nS), 16), "s": pred})
            s = f[["date", "store_nbr", "family"]].merge(E, on=["date", "store_nbr", "family"], how="left").s.fillna(0).values
            s = s - pd.Series(s).groupby([f.store_nbr.values, f.family.values]).transform("mean").values
            np.save(f"pp/hier/out/shape_{tag}_{w}.npy", s); print(w, "ok", flush=True)
        if chk == "mk":
            imp = pd.Series(mdl.feature_importance("gain"), index=cols).sort_values(ascending=False); print((imp / imp.sum()).round(3).head(12).to_string())
