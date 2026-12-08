"""Bản sửa của huong_moi_ngoai_mau.py: bỏ hẳn SCHOOL (V7 đã có mô hình SCHOOL riêng và đã dò S1/S2), chỉ dùng mô hình không chuyên SCHOOL,
P học trên dòng ngoài SCHOOL. Thêm: độ mới của (u − V7) trên kỳ chấm so với kho điểm cùng bộ chấm (A: 10 điểm) và kho A+K."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thu_vien_thanh_phan import get; from du_lieu_cua_so import load
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ROOT = os.path.expanduser("~/mnt/store-sales-forecasting")
C, info = get(); D = load(); names = sorted(n for n in C if not n.startswith("SCHOOL"))
NS = {w: D[w]["fam"] != "SCHOOL AND OFFICE SUPPLIES" for w in ("val1", "val2", "test", "kag")}
Y = {w: D[w]["y"][NS[w]] for w in ("val1", "val2", "test")}; A = {w: np.vstack([C[n][w][NS[w]] for n in names]) for w in NS}
SID = {w: (pd.Series(D[w]["store"]).astype(str).values + "|" + D[w]["fam"])[NS[w]] for w in NS}
rm = lambda p, y: float(np.sqrt(np.mean((p - y) ** 2)))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "huong_moi_ngoai_mau.py"), encoding="utf-8").read()
exec(src[src.index("def simplex"):src.index("def fitP")])
def fitP(ws):
    E = np.hstack([A[w] - Y[w] for w in ws]); return simplex(E @ E.T / E.shape[1])
WP = {"val2": fitP(["val1"]), "test": fitP(["val1", "val2"]), "kag": fitP(["val1", "val2", "test"])}; P = {w: WP[w] @ A[w] for w in WP}
print(f"[ngoài SCHOOL] P: val2 {rm(P['val2'], Y['val2']):.5f} | test {rm(P['test'], Y['test']):.5f}; TB đều {len(names)} mô hình: val2 {rm(A['val2'].mean(0), Y['val2']):.5f} test {rm(A['test'].mean(0), Y['test']):.5f}")
sm = lambda v, w: pd.Series(v).groupby(SID[w]).transform("mean").to_numpy()
rows = []
for i, n in enumerate(names):
    for kind in ("tho", "hinh_dang"):
        f = (lambda w: A[w][i] - P[w]) if kind == "tho" else (lambda w: (A[w][i] - sm(A[w][i], w)) - (P[w] - sm(P[w], w)))
        d2 = f("val2"); m2 = np.mean(d2 ** 2); a = -np.mean(d2 * (P["val2"] - Y["val2"])) / m2
        if kind == "tho": a = float(np.clip(a, 0, 1))
        dt = f("test"); b = rm(P["test"], Y["test"])
        rows.append(dict(loai=kind, ten=n, alpha_val2=a, alpha_test=-np.mean(dt * (P["test"] - Y["test"])) / np.mean(dt ** 2),
                         d_test=(rm(P["test"] + a * dt, Y["test"]) - b) * 1e5, d_05=(rm(P["test"] + .5 * a * dt, Y["test"]) - b) * 1e5, d_15=(rm(P["test"] + 1.5 * a * dt, Y["test"]) - b) * 1e5))
df = pd.DataFrame(rows); df["on_dinh"] = (np.sign(df.alpha_val2) == np.sign(df.alpha_test)) & (df.alpha_val2.abs() > 0.02)
df = df.sort_values("d_test"); df.to_csv(os.path.join(OUT, "huong_moi_ngoai_school.csv"), index=False)
print("có lợi ở test:", int((df.d_test < 0).sum()), "/", len(df), "| α cùng dấu val2→test:", int(df.on_dinh.sum()))
print(df.head(10).round(3).to_string(index=False))
np.savez(os.path.expanduser("~/work/P_ns.npz"), Pkag=P["kag"], names=np.array(names), WP=WP["kag"])
