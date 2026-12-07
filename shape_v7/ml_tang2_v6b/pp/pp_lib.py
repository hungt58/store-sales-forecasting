"""Thư viện dùng chung cho nghiên cứu hậu xử lý: nạp dữ liệu, tập chấm "sạch", RMSLE, khung LOWO."""
import pickle, numpy as np, pandas as pd

SCH = "SCHOOL AND OFFICE SUPPLIES"
WINS = ["p16a", "p16b", "val1", "val2", "test"]          # thứ tự thời gian
PREV = {"p16b": "p16a", "val2": "val1", "test": "val2", "kag": "test"}   # kỳ liền trước (liền kề)
# Loại khỏi tập chấm: cửa hàng đóng cửa / chưa mở trong kỳ (không dự báo được, không có ở kag)
EXCL = {"p16a": [18, 52], "p16b": [18, 25, 52], "p16c": [52]}


def load():
    z = pickle.load(open("pp/frames.pkl", "rb"))
    fr = {}
    for w, (f, M) in z["frames"].items():
        f = f.copy()
        f["clean"] = ~f.store_nbr.isin(EXCL.get(w, []))
        f["r"] = f.ly - f.p
        fr[w] = (f, M)
    return fr, z["B"]


def rmsle(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def score(f, p, clean=True):
    m = f.clean.values if clean else np.ones(len(f), bool)
    return rmsle(f.ly.values[m], np.maximum(p, 0)[m])


def lowo(fr, fit_fn, apply_fn, wins=WINS, clean=True):
    """Leave-one-window-out: tham số học trên 4 kỳ còn lại (chỉ dòng sạch), áp vào kỳ để ra.
    fit_fn(list_of_frames) -> params ; apply_fn(frame, params) -> lp mới.
    Trả về dict w -> (rmsle_base, rmsle_new). Với test, mọi kỳ còn lại đều đứng trước => chấm tiến (forward) đúng nghĩa."""
    out = {}
    for w in wins:
        tr = [fr[x][0][fr[x][0].clean] for x in wins if x != w]
        prm = fit_fn(tr)
        f = fr[w][0]
        out[w] = (score(f, f.p.values, clean), score(f, apply_fn(f, prm), clean))
    return out


def forward(fr, fit_fn, apply_fn, clean=True):
    """Chỉ học từ các kỳ đứng trước: val1 <- p16a,p16b ; val2 <- +val1 ; test <- +val2."""
    out = {}
    for i, w in enumerate(WINS):
        if i < 2: continue
        tr = [fr[x][0][fr[x][0].clean] for x in WINS[:i]]
        prm = fit_fn(tr); f = fr[w][0]
        out[w] = (score(f, f.p.values, clean), score(f, apply_fn(f, prm), clean))
    return out


def summarize(name, res):
    d = {w: res[w][1] - res[w][0] for w in res}
    return dict(method=name, **{f"d_{w}": d[w] for w in res}, d_mean=float(np.mean(list(d.values()))),
                n_better=int(sum(v < 0 for v in d.values())), n=len(d))
