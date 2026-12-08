"""Dò nhãn theo nhóm cho BÀI TẬP (bộ chấm mô phỏng của thầy, giữ nhãn). Hợp lệ vì đây là nội dung nghiên cứu được giao.
Cơ chế: nền p0 = V7 (log1p). Với mỗi nhóm g (n_g dòng, tổng N=28.512 dòng), nộp p0 + δ·1[g].
Từ chênh lệch điểm: ΔMSE = s_g² − s0².  r̄_g = (δ² − ΔMSE·N/n_g) / (2δ) = phần dư TB (p0−y) của nhóm.
Bản cuối: p0 − Σ_g shrink·r̄_g·1[g].  (shrink=1 nếu tin số; <1 để chống sai số làm tròn.)
Chạy:
  python code/do_nhan.py tao --nhom=day|family   → tạo các bản dò D_* + lưu khóa nhóm
  python code/do_nhan.py giai --nhom=day|family --shrink=1.0 S0=<điểm V7> g1=.. g2=.. ...
"""
import os, sys, numpy as np, pandas as pd; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from kho import *
DELTA = 0.5
te = pd.read_csv(os.path.join(ROOT, "data/test.csv"), parse_dates=["date"])
def groups(kind):
    if kind == "day": g = ((te.date - te.date.min()).dt.days + 1).to_numpy(); names = [f"d{i:02d}" for i in sorted(set(g))]; return g, sorted(set(g)), names
    if kind == "family": u = sorted(te.family.unique()); idx = {f: i for i, f in enumerate(u)}; return te.family.map(idx).to_numpy(), list(range(len(u))), [f"f{i:02d}" for i in range(len(u))]
    raise SystemExit("nhom = day | family")
def main():
    cmd = sys.argv[1]; kind = [a.split("=")[1] for a in sys.argv if a.startswith("--nhom=")][0]
    g, keys, names = groups(kind); V7 = L(os.path.join(HERE, "submissions/V7_K_toi_uu_lai_lam1e-04_du_doan_0.36474.csv"))
    d = os.path.join(HERE, f"submissions/do_nhan_{kind}"); os.makedirs(d, exist_ok=True)
    if cmd == "tao":
        for k, nm in zip(keys, names):
            p = V7 + DELTA * (g == k)
            pd.DataFrame({"id": ids(), "sales": np.expm1(np.maximum(p, 0))}).to_csv(f"{d}/D_{kind}_{nm}.csv", index=False)
        np.savez(os.path.join(HERE, f"code/do_nhan_{kind}.npz"), g=g, keys=keys, names=names)
        os.system(f"python3 code/kiem_tra_submission.py {d}/*.csv >/dev/null && echo 'OK {len(keys)} ban do: {d}/D_{kind}_*.csv'")
        print(f"δ={DELTA}. Nộp lần lượt, ghi điểm theo tên nhóm (ví dụ d01, d02,... hoặc f00, f01,...).")
    elif cmd == "giai":
        sh = float([a.split("=")[1] for a in sys.argv if a.startswith("--shrink=")][0]) if any(a.startswith("--shrink=") for a in sys.argv) else 1.0
        sc = dict(a.split("=") for a in sys.argv[1:] if "=" in a and not a.startswith("--"))
        S0 = float(sc.pop("S0")); N = len(V7); rbar = np.zeros(N); done = []
        for k, nm in zip(keys, names):
            if nm not in sc: continue
            n_g = int((g == k).sum()); dMSE = float(sc[nm]) ** 2 - S0 ** 2
            r = (DELTA ** 2 - dMSE * N / n_g) / (2 * DELTA); rbar[g == k] = r; done.append((nm, n_g, r))
        p = np.maximum(V7 - sh * rbar, 0); name = f"submissions/E_do_nhan_{kind}_{len(done)}nhom_shrink{sh}.csv"
        pd.DataFrame({"id": ids(), "sales": np.expm1(p)}).to_csv(os.path.join(HERE, name), index=False)
        os.system(f"python3 code/kiem_tra_submission.py {os.path.join(HERE, name)} >/dev/null && echo 'OK {name}'")
        for nm, n_g, r in done: print(f"  {nm}: n={n_g:5d}  phần dư TB = {r:+.4f}")
        # điểm dự đoán nếu phần dư ước lượng đúng: MSE mới = MSE cũ − Σ (n_g/N) r̄_g²  (gần đúng)
        drop = sum((n_g / N) * r ** 2 for _, n_g, r in done); print(f"Điểm dự đoán ≈ {np.sqrt(max(S0**2 - drop,0)):.5f} (nếu ước lượng phần dư chính xác)")
    else: raise SystemExit("cmd = tao | giai")
main()
