"""Tìm thành phần 'thực sự khác' có bằng chứng ngoài mẫu.
P = tổ hợp lồi (w≥0, Σw=1) của 66 họ mô hình, học trên các kỳ TRƯỚC (val2←val1; test←val1+val2; kag←val1+val2+test): proxy mạnh cho phần mô hình nền của V7.
Mỗi hướng u (mô hình thô, 'hình dạng theo ngày' = giữ mức chuỗi của P, lấy hình dạng của u; nghiêng theo h):
  α* học bằng dạng bậc hai trên val2 (đáy parabol, có nhãn), GIỮ NGUYÊN áp lên test. Báo Δ test với α, 0,5α, 1,5α."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thu_vien_thanh_phan import get; from du_lieu_cua_so import load
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C, info = get(); D = load(); names = sorted(C); W = ["val1", "val2", "test", "kag"]
Y = {w: D[w]["y"] for w in ("val1", "val2", "test")}; SCH = {w: D[w]["fam"] == "SCHOOL AND OFFICE SUPPLIES" for w in W}
H = {w: D[w]["h"] for w in W}; SID = {w: pd.Series(D[w]["store"]).astype(str).values + "|" + D[w]["fam"] for w in W}
rm = lambda p, y: float(np.sqrt(np.mean((p - y) ** 2)))
def simplex(G, it=8000):
    K = len(G); w = np.full(K, 1 / K); L = 2 * np.linalg.eigvalsh(G).max(); z = w.copy(); t = 1.0
    def proj(v):
        u = np.sort(v)[::-1]; c = np.cumsum(u) - 1; r = np.nonzero(u - c / np.arange(1, K + 1) > 0)[0][-1]; return np.maximum(v - c[r] / (r + 1), 0)
    for _ in range(it):
        wn = proj(z - 2 * (G @ z) / L); tn = (1 + np.sqrt(1 + 4 * t * t)) / 2; z = wn + (t - 1) / tn * (wn - w); w, t = wn, tn
    return w
def fitP(ws):
    E = np.hstack([np.vstack([C[n][w] for n in names]) - Y[w] for w in ws]); G = E @ E.T / E.shape[1]; return simplex(G)
WP = {"val2": fitP(["val1"]), "test": fitP(["val1", "val2"]), "kag": fitP(["val1", "val2", "test"])}
P = {w: WP[w] @ np.vstack([C[n][w] for n in names]) for w in WP}
print(f"P (học kỳ trước, giữ nguyên): val2 {rm(P['val2'], Y['val2']):.5f} | test {rm(P['test'], Y['test']):.5f}")
print("  trọng số kag lớn nhất:", [(n, round(x, 3)) for x, n in sorted(zip(WP['kag'], names))[-6:]])
def smean(v, w): return pd.Series(v).groupby(SID[w]).transform("mean").to_numpy()
def direction(kind, n, w):
    if kind == "tho": return C[n][w] - P[w]
    if kind == "hinh_dang": u = C[n][w]; return np.where(SCH[w], 0, (u - smean(u, w)) - (P[w] - smean(P[w], w)))
    if kind == "nghieng": return np.where(SCH[w], 0, (H[w] - 8.5) / 7.5)
rows = []; dirs = {}
for kind in ("tho", "hinh_dang"):
    for n in names:
        if kind == "hinh_dang" and n.startswith("SCHOOL"): continue
        dirs[(kind, n)] = None
dirs[("nghieng", "h")] = None
for (kind, n) in dirs:
    d2 = direction(kind, n, "val2"); e2 = P["val2"] - Y["val2"]; m2 = np.mean(d2 ** 2)
    if m2 < 1e-12: continue
    a = -np.mean(d2 * e2) / m2
    if kind == "tho": a = float(np.clip(a, 0, 1))
    dt = direction(kind, n, "test"); bt = rm(P["test"], Y["test"])
    r = dict(loai=kind, ten=n, alpha_val2=a, loi_val2=(rm(P["val2"] + a * d2, Y["val2"]) - rm(P["val2"], Y["val2"])) * 1e5)
    for k, f in (("d_test", 1.0), ("d_test_0.5a", 0.5), ("d_test_1.5a", 1.5)): r[k] = (rm(P["test"] + f * a * dt, Y["test"]) - bt) * 1e5
    r["alpha_test_toi_uu"] = -np.mean(dt * (P["test"] - Y["test"])) / np.mean(dt ** 2); rows.append(r)
df = pd.DataFrame(rows).sort_values("d_test"); df.to_csv(os.path.join(OUT, "huong_moi_ngoai_mau.csv"), index=False)
print("\nHướng tốt nhất khi học α ở val2 rồi giữ nguyên ở test (1e-5, âm = tốt):")
print(df.head(15).round(3).to_string(index=False))
print("\nSố hướng có lợi ở test:", int((df.d_test < 0).sum()), "/", len(df), "| cùng dấu α val2 và α test:", int((np.sign(df.alpha_val2) == np.sign(df.alpha_test_toi_uu)).sum()))
print(df[df.loai == "nghieng"].round(3).to_string(index=False))
np.savez(os.path.expanduser("~/work/P.npz"), P=np.array(P, dtype=object), WP=np.array(WP, dtype=object), names=np.array(names))
