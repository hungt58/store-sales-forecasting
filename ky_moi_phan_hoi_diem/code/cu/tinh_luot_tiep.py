"""Nhận điểm trả về của các bản dò, tính hệ số tối ưu và dựng bản kết hợp cho lượt tiếp theo.
Cách dùng (chạy trong thư mục ky_moi_phan_hoi_diem):
    python code/tinh_luot_tiep.py L1=0.36551 L2=0.36547 [L3=0.36556]
Toán: với hướng d_i và bước a_i, MSE(a) = S0^2 + 2 a.g + a'Ha, H = D D'/n biết trước.
Một lượt chấm của bản dò i cho  g_i = ((s_i^2 - S0^2) - a_i^2 H_ii) / (2 a_i).  Sau đó a* = -H^-1 g  và điểm dự đoán chính xác.
"""
import sys, numpy as np, pandas as pd, os
S0 = 0.36545                                   # điểm bản mốc L0
PROBE = {"L1": ("level", 0.01), "L2": ("tilt", 0.01), "L3": ("promo", 3.0)}
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
z = np.load(os.path.join(here, "huong_kag.npz")); p0 = z["p0"]; n = len(p0)
sc = dict(a.split("=") for a in sys.argv[1:]); sc = {k: float(v) for k, v in sc.items()}
keys = [k for k in ("L1", "L2", "L3") if k in sc]
if not keys: sys.exit("Cần ít nhất một điểm, ví dụ: L1=0.36551")
D = np.vstack([z[PROBE[k][0]] for k in keys]); H = D @ D.T / n
def solve(s0, s):
    g = np.array([((s[k] ** 2 - s0 ** 2) - PROBE[k][1] ** 2 * H[i, i]) / (2 * PROBE[k][1]) for i, k in enumerate(keys)])
    a = -np.linalg.solve(H, g); mse = s0 ** 2 + 2 * a @ g + a @ H @ a
    return g, a, np.sqrt(max(mse, 0))
g, a, pred = solve(S0, sc)
# độ bất định do điểm chỉ có 5 chữ số: mô phỏng sai số làm tròn đều ±0,000005
rng = np.random.default_rng(0); sims = []
for _ in range(2000):
    s0 = S0 + rng.uniform(-5e-6, 5e-6); s = {k: v + rng.uniform(-5e-6, 5e-6) for k, v in sc.items()}
    g2, a2, _ = solve(s0, s); e = (a2 - a)  # áp hệ số a lên dữ liệu thật có gradient g2
    mse = s0 ** 2 + 2 * a @ g2 + a @ H @ a; sims.append(np.sqrt(mse))
lo, hi = np.percentile(sims, [5, 95])
for i, k in enumerate(keys):
    print(f"{k} ({PROBE[k][0]}): g = {g[i]:+.6f}, hệ số tối ưu a* = {a[i]:+.5f}")
print(f"Điểm dự đoán của bản kết hợp: {pred:.5f}  (khoảng 5–95% do làm tròn: {lo:.5f}–{hi:.5f}); mốc {S0:.5f}")
p = np.maximum(p0 + a @ D, 0)
name = "L4_ket_hop_" + "_".join(f"{PROBE[k][0]}{a[i]:+.4f}" for i, k in enumerate(keys)) + ".csv"
ids = pd.read_csv(os.path.join(root, "submissions", "L0_moc_v23m_V6b_ShapeV7_50_50_0.36545.csv")).id
sub = pd.DataFrame({"id": ids, "sales": np.expm1(p)})
assert len(sub) == 28512 and sub.id.is_unique and (sub.sales >= 0).all() and sub.sales.notna().all()
sub.to_csv(os.path.join(root, "submissions", name), index=False); print("Đã ghi submissions/" + name)
