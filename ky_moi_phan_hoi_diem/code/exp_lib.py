"""Thử nghiệm hậu xử lý trên dự báo nền ngoài mẫu (bản 0,36634) cho 8 kỳ 16 ngày có nhãn.
Mỗi thay đổi học tham số CHỈ từ các kỳ đứng trước kỳ được chấm (forward, theo thời gian)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'pp'); from pp_lib import load, score
SCH = "SCHOOL AND OFFICE SUPPLIES"
ORDER = ["p16c", "p16a", "p16b", "p17h2", "p17h1", "val1", "val2", "test"]
TARGETS = ["p16b", "p17h1", "val1", "val2", "test"]
SKIP_TRAIN = {"p17h2"}          # kỳ bất thường (RMSLE 0,549, lệch -0,063): không dùng để học

def payday_bucket(d):
    dom = d.dt.day; last = d.dt.days_in_month
    return np.select([dom == last, dom == 1, dom == 15, dom == 16, dom == 2], ["eom", "d1", "d15", "d16", "d2"], "other")

def prep(f):
    f = f.copy()
    f["sk"] = f.store_nbr.astype(str) + "|" + f.family
    f["c"] = f.r - f.groupby("sk").r.transform("mean")     # sai số đã căn giữa theo chuỗi trong kỳ
    f["pay"] = payday_bucket(f.date)
    f["pj"] = np.digitize(f.onpromotion - f.promo28, [-5, -1, 1, 5, 20, 60])
    f["hc"] = f.h - 8.5
    return f

def cat_fit(key):
    def fit(tr):
        d = pd.concat(tr); d = d[d.family != SCH]
        g = d.groupby(key).c.agg(["sum", "count"])
        return (g["sum"] / (g["count"] + 200)).to_dict()      # co về 0 với nhóm ít dòng
    return fit
def cat_apply(key, s=1.0):
    def ap(f, prm):
        k = list(zip(*[f[c] for c in key])) if isinstance(key, list) else f[key]
        adj = pd.Series(k).map(prm).fillna(0).to_numpy()
        return np.where(f.family == SCH, f.p, f.p + s * adj)
    return ap

def slope_fit(tr):
    d = pd.concat(tr); d = d[d.family != SCH]
    return {fam: float((g.c * g.hc).sum() / ((g.hc ** 2).sum() + 1e3)) for fam, g in d.groupby("family")}
def slope_apply(s=1.0):
    return lambda f, prm: np.where(f.family == SCH, f.p, f.p + s * f.family.map(prm).fillna(0) * f.hc)

def anchor_fit(col):
    def fit(tr):
        d = pd.concat(tr); d = d[(d.family != SCH) & d[col].notna()]
        x = (d[col] - d.pm).to_numpy(); return float((x * d.r).sum() / ((x * x).sum() + 1e-9))
    return fit
def anchor_apply(col, s=1.0):
    return lambda f, b: np.where((f.family == SCH) | f[col].isna(), f.p, f.p + s * b * (f[col] - f.pm))

def zero_fit(tr): return None
def zero_apply(f, _):
    m = (f.zero56 >= 1.0) & (f.onpromotion == 0)
    return np.where(m, 0.0, f.p)

def evaluate(fr, fit, ap):
    out = {}
    for w in TARGETS:
        i = ORDER.index(w)
        tr = [fr[x][fr[x].clean] for x in ORDER[:i] if x not in SKIP_TRAIN]
        prm = fit(tr); f = fr[w]
        out[w] = (score(f, f.p.values), score(f, np.asarray(ap(f, prm), float)))
    return out
