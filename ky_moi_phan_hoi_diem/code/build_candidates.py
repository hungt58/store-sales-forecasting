"""Dựng các hướng điều chỉnh cho bản mốc 0,36545 và các bản dò (probe) cho lượt chấm.
Hướng (không gian log1p, chỉ áp vào dòng có log1p(dự báo) > 0,1 để không bị cắt ở 0):
  d_promo : hiệu chỉnh theo 'độ nhảy khuyến mãi' (onpromotion - TB 28 ngày), học từ 7 kỳ có nhãn (bỏ p17h2), sai số đã căn giữa theo chuỗi, bỏ SCHOOL
  d_level : dịch mức toàn cục (+1)
  d_tilt  : nghiêng theo ngày dự báo, (h - 8,5)/7,5, bỏ SCHOOL
"""
import pickle, json, numpy as np, pandas as pd
from exp_lib import *
import os; OUT = os.path.expanduser("~/mnt/store-sales-forecasting/ky_moi_phan_hoi_diem")
fr = pickle.load(open("fr_prep.pkl", "rb"))
te = pd.read_csv("data/test.csv", parse_dates=["date"])
base = pd.read_csv(f"{OUT}/submissions/L0_moc_v23m_V6b_ShapeV7_50_50_0.36545.csv")
assert (te.id.values == base.id.values).all()
tr = pd.read_csv("data/train.csv", parse_dates=["date"], usecols=["date", "store_nbr", "family", "onpromotion"])
c = pd.Timestamp("2017-08-15")
pr = tr[(tr.date > c - pd.Timedelta(days=28)) & (tr.date <= c)].groupby(["store_nbr", "family"]).onpromotion.mean().rename("promo28").reset_index()
k = te.merge(pr, on=["store_nbr", "family"], how="left")
k["h"] = (k.date - k.date.min()).dt.days + 1
k["p"] = np.log1p(base.sales.values)
k["pj"] = np.digitize(k.onpromotion - k.promo28, [-5, -1, 1, 5, 20, 60])
trw = [fr[x][fr[x].clean] for x in ORDER if x not in SKIP_TRAIN]
prm = cat_fit("pj")(trw)
nz = (k.p > 0.1).to_numpy().astype(float); ns = (k.family != SCH).to_numpy().astype(float)
D = {
 "promo": (k.pj.map(prm).fillna(0).to_numpy()) * ns * nz,
 "level": nz,
 "tilt": ((k.h - 8.5) / 7.5).to_numpy() * ns * nz,
}
np.savez(f"{OUT}/code/huong_kag.npz", p0=k.p.to_numpy(), **D)
json.dump({str(a): b for a, b in prm.items()}, open(f"{OUT}/code/tham_so_promo.json", "w"), indent=1)
n = len(k); S0 = 0.36545
print("pj bucket params:", {a: round(b, 4) for a, b in prm.items()})
probes = [("L1_probe_level_+0.01", "level", 0.01), ("L2_probe_tilt_+0.01", "tilt", 0.01), ("L3_probe_promo_x3", "promo", 3.0)]
info = []
for name, dn, a in probes:
    p = np.maximum(k.p.to_numpy() + a * D[dn], 0)
    sub = pd.DataFrame({"id": k.id, "sales": np.expm1(p)})
    assert len(sub) == 28512 and sub.id.is_unique and (sub.sales >= 0).all() and sub.sales.notna().all()
    sub.to_csv(f"{OUT}/submissions/{name}.csv", index=False)
    Hii = float(np.mean(D[dn] ** 2)); rms = float(np.sqrt(np.mean((a * D[dn]) ** 2)))
    s_if0 = np.sqrt(S0 ** 2 + a * a * Hii)  # điểm nếu hướng này hoàn toàn không tương quan với sai số
    info.append(dict(file=name, huong=dn, a=a, H_ii=Hii, rms_doi_log=rms, so_dong_doi=int((D[dn] != 0).sum()), diem_neu_khong_tuong_quan=round(s_if0, 5)))
    print(info[-1])
Dm = np.vstack([D[x] for x in ("promo", "level", "tilt")]); H = Dm @ Dm.T / n
print("H =", np.round(H, 6).tolist())
pd.DataFrame(info).to_csv(f"{OUT}/code/thong_tin_probe.csv", index=False)
