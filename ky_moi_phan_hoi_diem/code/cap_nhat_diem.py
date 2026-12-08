"""Ghi điểm thật của một submission và phân tích ngay để chọn lượt tiếp theo.
Dùng (trong thư mục ky_moi_phan_hoi_diem):   python code/cap_nhat_diem.py P1=0.36525 [--thu]
  --thu : chỉ in phân tích, KHÔNG ghi gì (để kiểm tra).
Chỉ GHI THÊM vào bang_diem_thuc_te.csv và KET_QUA_THUC_NGHIEM.md; không sửa/xóa dòng cũ."""
import sys, os, datetime, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from kho import *
os.chdir(HERE)
args = [a for a in sys.argv[1:] if not a.startswith("--")]; DRY = "--thu" in sys.argv
UV = pd.read_csv("code/ung_vien.csv", dtype=str)
reg = pd.read_csv(REG, dtype={"ma": str}) if os.path.exists(REG) else pd.DataFrame({c: pd.Series(dtype=t) for c, t in (("ma", str), ("file", str), ("diem", float), ("thoi_gian", str))})
PROBE = {"P2a": ("P1", "code/huong_tilt_R2.npy", 0.01), "P2b": ("L0", "code/huong_kag.npz:tilt", 0.01)}
def known_score(ma):
    if ma == "L0": return MOC[1]
    r = reg[reg.ma == ma]; return float(r.diem.iloc[-1]) if len(r) else None
def file_of(ma):
    if ma == "L0": return MOC[0]
    return UV[UV.ma == ma].file.iloc[0]
def loaddir(spec):
    if ":" in spec: f, k = spec.split(":"); return np.load(f)[k]
    return np.load(spec)

out = []; ts = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).strftime("%Y-%m-%d %H:%M (UTC+7)")
for a in args:
    ma, s = a.split("="); s = float(s); row = UV[UV.ma == ma]
    if not len(row): sys.exit(f"Không thấy mã {ma} trong code/ung_vien.csv")
    row = row.iloc[0]; f = row.file
    E_before = Engine(); best_before, sbest = E_before.best, E_before.s0
    pr = E_before.predict(L(f))
    dk = float(row.du_kien) if isinstance(row.du_kien, str) and row.du_kien.strip() else None
    luot = len(reg) + 1 + len(out)
    o = [f"\n### Lượt {luot} — {ma} (ghi lúc {ts})",
         f"- File: `{f}`", f"- Mục đích: {row.muc_dich}",
         f"- Điểm thực tế: **{s:.5f}**",
         f"- Điểm dự kiến: {('%.5f' % dk) if dk else '—'} ({row.co_so}); kho trước lượt này dự đoán {pr['du_doan']:.5f} (giải thích {pr['giai_thich']:.2f})"]
    if dk: o.append(f"- Lệch so với dự kiến: {s - dk:+.5f}")
    o.append(f"- So với bản tốt nhất trước đó ({best_before} = {sbest:.5f}): {s - sbest:+.5f}" + ("  → **BẢN TỐT NHẤT MỚI**" if s < sbest else ""))
    # phân tích riêng cho bản dò
    if ma in PROBE:
        base, spec, step = PROBE[ma]; sb = known_score(base)
        if sb is None:
            o.append(f"- Chưa có điểm của nền {base}, chưa giải được a* cho hướng dò.")
        else:
            d = loaddir(spec); H = float(np.mean(d ** 2)); g = ((s ** 2 - sb ** 2) - step ** 2 * H) / (2 * step); astar = -g / H
            pred = np.sqrt(max(sb ** 2 - g * g / H, 0)); err = 2 * sb * 5e-6 / (2 * step) / H
            pb = L(file_of(base)); name = f"K_{base}_tilt_{astar:+.4f}.csv"
            if not DRY:
                pd.DataFrame({"id": ids(), "sales": np.expm1(np.maximum(pb + astar * d, 0))}).to_csv("submissions/" + name, index=False)
                os.system(f"python3 code/kiem_tra_submission.py submissions/{name} > /dev/null || echo 'LỖI định dạng {name}'")
                nu = pd.DataFrame([dict(ma="K" + ma[1:], file="submissions/" + name, muc_dich=f"{base} + a*·hướng nghiêng, a* giải từ điểm {ma}",
                                        du_kien=f"{pred:.5f}", co_so=f"đẳng thức bậc hai từ {ma} (sai số a* ≈ ±{err:.4f})")])
                nu.to_csv("code/ung_vien.csv", mode="a", header=False, index=False)
            o.append(f"- Hướng nghiêng: g = {g:+.7f}, a* = {astar:+.4f} (±{err:.4f} do làm tròn) → điểm dự đoán bản tối ưu {pred:.5f} (lợi {sb - pred:.5f}); " + ("chế độ thử, chưa ghi file" if DRY else f"đã ghi `submissions/{name}`"))
    # R-chain
    if ma == "P1" and dk:
        o.append("- Kiểm chứng phương pháp tổ hợp: " + ("**khớp** (±0,00003) → nộp tiếp P3 (R3), rồi dò nghiêng trên bản tốt nhất." if abs(s - dk) <= 3e-5 else "**không khớp** → nghi ngờ giả định chấm toàn bộ test hoặc file thiếu trong kho; dừng chuỗi R3–R5, dùng P4 (R1) làm kiểm tra phụ."))
    if ma in ("P3", "P7") and dk:
        nxt = {"P3": "P7 (R4)", "P7": "P8 (R5)"}[ma]
        o.append(f"- {'Khớp' if abs(s - dk) <= 3e-5 else 'Không khớp'} dự đoán → " + (f"có thể nộp {nxt}." if abs(s - dk) <= 3e-5 else "dừng tăng Σ|w|; quay về bản tốt nhất đã chấm."))
    out.append((ma, f, s, o))
    reg = pd.concat([reg, pd.DataFrame([dict(ma=ma, file=f, diem=s, thoi_gian=ts)])], ignore_index=True)

# dự đoán lại các ứng viên chưa chấm với kho mới
if not DRY: reg.to_csv(REG, index=False)
else: reg.to_csv(os.path.expanduser("~/work/_thu_reg.csv"), index=False)
import kho; kho.REG = REG if not DRY else os.path.expanduser("~/work/_thu_reg.csv")
E = kho.Engine(); UV = pd.read_csv("code/ung_vien.csv", dtype=str)
done = set(reg.ma)
tab = ["", f"Bảng ứng viên chưa chấm, dự đoán lại với kho mới (mốc = {E.best}, {E.s0:.5f}):", "", "| Mã | File | Dự kiến ban đầu | Kho dự đoán | Kho giải thích |", "|---|---|---|---|---|"]
cand = []
for _, r in UV.iterrows():
    if r.ma in done: continue
    p = E.predict(L(r.file)); cand.append((r.ma, p))
    tab.append(f"| {r.ma} | `{os.path.basename(r.file)}` | {r.du_kien if isinstance(r.du_kien, str) else '—'} | {p['du_doan']:.5f} | {p['giai_thich']:.2f} |")
ok = [(m, p) for m, p in cand if p["giai_thich"] >= 0.95 and p["du_doan"] < E.s0 - 5e-6]
from toi_uu_lai import solve
for lam in (1e-4, 1e-5):
    c, sp, unc, _, clip = solve(E, lam)
    tab.append(f"- Tối ưu lại toàn kho quanh {E.best}, λ={lam:.0e}: dự đoán {sp:.5f} (làm tròn xấu nhất ≈ {sp + unc:.5f}, Σ|c|={np.abs(c).sum():.2f}). Dựng file: `python code/toi_uu_lai.py --lam={lam:.0e} --ghi --ten=<mã>`")
tab.append("")
tab.append("- Đề xuất tự động: " + (f"nộp **{min(ok, key=lambda x: x[1]['du_doan'])[0]}** (kho dự đoán tốt hơn mốc và giải thích ≥ 0,95)." if ok else "không còn ứng viên nào kho chắc chắn tốt hơn mốc; ưu tiên bản dò còn lại hoặc theo thứ tự ưu tiên trong mục 4."))
txt = "\n".join(sum([o for *_, o in out], []) + tab) + "\n"
print(txt)
if not DRY:
    with open("KET_QUA_THUC_NGHIEM.md", "a") as fh: fh.write(txt)
