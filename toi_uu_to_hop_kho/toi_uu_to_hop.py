"""Tìm tổ hợp dự báo có RMSLE thấp hơn từ toàn bộ kho của nhóm, chấm tiến theo thời gian.

Chạy từ thư mục gốc dự án:
    python3 toi_uu_to_hop_kho/toi_uu_to_hop.py [--lam 1e-5] [--khong-quet-zip]

Script chỉ đọc. Mọi tệp mới nằm trong toi_uu_to_hop_kho/ket_qua/.
Không mở, đọc, import hay chạy submit.py và check.py; trình quét bỏ qua mọi tệp .py.

Các bước
1. Kiểm kê CSV (trên đĩa và trong zip): căn theo id, kiểm tra định dạng, loại bản trùng nội dung,
   xác định cửa sổ 16 ngày và bản nào có dự báo ngoài mẫu (khớp một thành viên kho có val1/val2/test).
2. Nạp kho dự báo ngoài mẫu (thang log1p):
   - Kho A: 22 nhánh nền, 8 kỳ có nhãn (bỏ p17h2 khi học vì bất thường) và kỳ chấm (kag).
   - Kho B: mọi nhóm mô hình trong submissions/cache_v*/ có đủ val1, val2, test, kag (gộp seed).
3. Tối ưu trên dạng bậc hai của RMSLE²: MSE(w) = wᵀGw − 2bᵀw + c, tách riêng hai phân đoạn
   SCHOOL AND OFFICE SUPPLIES và phần còn lại. Ràng buộc Σw = 1.
   Các cách: EQ (trộn đều), NN (w ≥ 0), SG_B_S (có dấu, |w_i| ≤ B, Σ|w_i| ≤ S).
4. Chấm tiến: trọng số học trên các kỳ đứng trước, giữ nguyên khi chấm kỳ sau.
5. Chỉ xuất CSV ứng viên khi cách được chọn tốt hơn cả mốc trộn đều và mốc mô hình đơn tốt nhất
   ở >= 2 kỳ, ở đa số kỳ, và TB chênh âm. Kiểm tra định dạng trước khi ghi.
"""
import argparse, collections, glob, hashlib, io, json, os, re, sys, zipfile
import numpy as np, pandas as pd
from scipy.optimize import minimize

SCH = "SCHOOL AND OFFICE SUPPLIES"
BO_QUA = {"submit.py", "check.py"}           # không bao giờ đụng tới
N_DONG = 28512

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap.add_argument("--out", default=None)
ap.add_argument("--lam", type=float, default=1e-5, help="ridge kéo trọng số về trộn đều (đơn vị MSE log)")
ap.add_argument("--khong-quet-zip", action="store_true")
A = ap.parse_args()
ROOT = A.root
OUT = A.out or os.path.join(ROOT, "toi_uu_to_hop_kho", "ket_qua")
os.makedirs(OUT, exist_ok=True)
P = lambda *a: os.path.join(ROOT, *a)
V6 = P("ml_tang2_v6b")

# Cửa sổ 16 ngày: ngày đầu → tên kỳ
KY_NGAY = {"2016-07-15": "p16c", "2016-07-31": "p16a", "2016-08-16": "p16b", "2017-04-19": "p17h2",
           "2017-05-31": "p17h1", "2017-06-29": "val1", "2017-07-15": "val2", "2017-07-31": "test",
           "2017-08-16": "kag"}
THU_TU = ["p16c", "p16a", "p16b", "p17h2", "p17h1", "val1", "val2", "test"]
BAT_THUONG = {"p17h2"}

sample = pd.read_csv(P("data", "sample_submission.csv"))
test_df = pd.read_csv(P("data", "test.csv"), parse_dates=["date"])
assert (sample.id.values == test_df.id.values).all(), "sample_submission và test.csv lệch thứ tự id"
ID_KAG = sample.id.values
SCH_KAG = (test_df.family == SCH).to_numpy()


# ---------------------------------------------------------------------------------------------
# 1. Kiểm kê CSV
# ---------------------------------------------------------------------------------------------
def _ds_csv():
    """Trả về (đường dẫn hiển thị, hàm mở) cho mọi CSV; bỏ .git, mọi .py và hai tệp cấm."""
    out = []
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x != ".git"]
        for f in files:
            if f in BO_QUA or not f.lower().endswith((".csv", ".zip")):
                continue
            p = os.path.join(d, f); rel = os.path.relpath(p, ROOT)
            if rel.startswith(os.path.relpath(OUT, ROOT)):
                continue
            if f.lower().endswith(".csv"):
                out.append((rel, lambda p=p: open(p, "rb").read()))
            elif not A.khong_quet_zip:
                try:
                    z = zipfile.ZipFile(p)
                except zipfile.BadZipFile:
                    continue
                for m in z.namelist():
                    b = os.path.basename(m)
                    if b in BO_QUA or not b.lower().endswith(".csv") or "__MACOSX" in m:
                        continue
                    out.append((f"{rel}::{m}", lambda z=z, m=m: z.read(m)))
    return sorted(out)


_train_id_ngay = None
def ngay_cua_id(ids):
    """id của train.csv → ngày (chỉ nạp cột id,date khi cần)."""
    global _train_id_ngay
    if _train_id_ngay is None:
        t = pd.read_csv(P("data", "train.csv"), usecols=["id", "date"])
        _train_id_ngay = t.set_index("id").date
    return _train_id_ngay.reindex(ids).values


def kiem_tra_dinh_dang(df):
    """Điều kiện nộp: đúng cột id,sales; 28.512 dòng; tập id đúng mẫu, không lặp; sales hữu hạn, không âm."""
    loi = []
    if list(df.columns) != ["id", "sales"]: loi.append("cột≠id,sales")
    if len(df) != N_DONG: loi.append(f"{len(df)} dòng")
    if "id" in df:
        if df.id.duplicated().any(): loi.append("id lặp")
        if set(df.id) != set(ID_KAG): loi.append("tập id ≠ mẫu")
    if "sales" in df:
        s = pd.to_numeric(df.sales, errors="coerce").to_numpy(float)
        if not np.isfinite(s).all(): loi.append("sales không hữu hạn")
        elif (s < 0).any(): loi.append("sales âm")
    return loi


def kiem_ke():
    rows, vec_kag = [], {}
    for rel, doc in _ds_csv():
        r = dict(tep=rel, loai="", ky="", so_dong=None, loi="", bam="", trung_voi="")
        try:
            raw = doc()
            hdr = raw[:2048].decode("utf-8", "replace").splitlines()[0].strip().lstrip("﻿").split(",")
        except Exception as e:
            r.update(loai="loi_doc", loi=str(e)[:80]); rows.append(r); continue
        cot_du_bao = [c for c in ("sales_pred", "pred") if c in hdr]
        if hdr[:2] == ["id", "sales"] and len(hdr) == 2:
            df = pd.read_csv(io.BytesIO(raw)); r["so_dong"] = len(df)
            if df.id.isin(ID_KAG).all():
                loi = kiem_tra_dinh_dang(df); r["loi"] = ";".join(loi); r["ky"] = "kag"
                r["loai"] = "bai_nop_kag" if not loi else "bai_nop_kag_loi"
                if not loi:
                    v = np.log1p(df.set_index("id").sales.reindex(ID_KAG).to_numpy(float))
                    h = hashlib.sha1(np.round(v, 6).tobytes()).hexdigest()[:12]; r["bam"] = h
                    vec_kag.setdefault(h, (rel, v))
            else:
                ng = ngay_cua_id(df.id.values[:1])[0] if df.id.min() < ID_KAG.min() else None
                r["ky"] = KY_NGAY.get(str(ng), str(ng)); r["loai"] = "nhan_hoac_ngoai_cua_so"
        elif cot_du_bao:
            df = pd.read_csv(io.BytesIO(raw)); r["so_dong"] = len(df); c = cot_du_bao[0]
            if "date" in df:
                ng = str(pd.to_datetime(df.date).min().date())
            elif "id" in df:
                ng = str(ngay_cua_id(df.id.values[:1])[0])
            else:
                ng = "?"
            r["ky"] = KY_NGAY.get(ng, ng)
            r["loai"] = "du_bao_ngoai_mau_co_nhan" if "sales" in df and r["ky"] != "kag" else "du_bao_khac"
            v = np.round(np.log1p(pd.to_numeric(df[c], errors="coerce").to_numpy(float)), 6)
            r["bam"] = hashlib.sha1(v.tobytes()).hexdigest()[:12]
        else:
            r["loai"] = "khong_phai_du_bao"
        rows.append(r)
    inv = pd.DataFrame(rows)
    first = {}
    for i, r in inv.iterrows():
        if r.bam:
            if r.bam in first: inv.at[i, "trung_voi"] = first[r.bam]
            else: first[r.bam] = r.tep
    return inv, vec_kag


# ---------------------------------------------------------------------------------------------
# 2. Nạp kho
# ---------------------------------------------------------------------------------------------
def _meta(w):
    if w in ("val1", "val2", "test"):
        return pd.read_csv(os.path.join(V6, f"meta_{w}.csv"), parse_dates=["date"])
    return pd.read_csv(os.path.join(V6, "submissions", f"cache_{w}", f"{w}_meta.csv"), parse_dates=["date"])


def nap_kho():
    # nhãn và phân đoạn cho mỗi kỳ có nhãn
    Y, S = {}, {}
    for w in THU_TU:
        m = _meta(w); assert len(m) == N_DONG and KY_NGAY[str(m.date.min().date())] == w
        Y[w] = np.log1p(m.sales.to_numpy(float)); S[w] = (m.family == SCH).to_numpy()
    S["kag"] = SCH_KAG

    # tất cả mảng trong cache_v*: tên → {kỳ: đường dẫn}
    files = collections.defaultdict(dict)
    for p in glob.glob(P("submissions", "cache_v*", "*.npy")):
        w, n = os.path.basename(p)[:-4].split("_", 1); files[n][w] = p
    W4 = ("val1", "val2", "test", "kag")

    # Kho B: nhóm theo tên bỏ hậu tố seed, chỉ giữ tên có đủ 4 kỳ và đúng 28.512 dòng
    nhom = collections.defaultdict(list); loai = {}
    for n, d in files.items():
        if not all(k in d for k in W4):
            loai[n] = "thiếu kỳ: có " + ",".join(sorted(d)); continue
        if any(np.load(d[k], mmap_mode="r").shape != (N_DONG,) for k in W4):
            loai[n] = "không phải dự báo theo dòng (shape khác)"; continue
        if n == "p_open":
            loai[n] = "xác suất mở cửa, không phải dự báo"; continue
        nhom[re.sub(r"_s\d+$", "", n)].append(n)
    B_ = {}
    for st, names in sorted(nhom.items()):
        arr = {w: np.mean([np.load(files[n][w]).astype(np.float64) for n in names], 0) for w in W4}
        if not all(np.isfinite(a).all() for a in arr.values()):
            loai[st] = "có NaN/inf"; continue
        chi_sch = st.startswith("SCHOOL_") or np.all(arr["val1"][~S["val1"]] == 0)
        if not chi_sch and np.sqrt(np.mean((arr["val1"] - Y["val1"]) ** 2)) > 2:
            loai[st] = "RMSLE val1 > 2: không phải dự báo log1p"; continue
        B_[st] = dict(arr=arr, chi_sch=chi_sch, seeds=len(names))
    # bỏ bản trùng nội dung
    seen = {}
    for st in list(B_):
        h = hashlib.sha1(b"".join(np.round(B_[st]["arr"][w], 7).tobytes() for w in W4)).hexdigest()
        if h in seen: loai[st] = f"trùng {seen[h]}"; del B_[st]
        else: seen[h] = st

    # Kho A: 22 nhánh nền trên 8 kỳ + kag (kag dựng lại bằng TB seed như nhóm đã làm)
    BR = json.load(open(os.path.join(V6, "branches.json")))
    A_ = {b: dict(arr={}, chi_sch=False, seeds=0) for b in BR}
    for w in THU_TU:
        z = np.load(os.path.join(V6, f"br_{w}.npz")) if w in ("val1", "val2", "test") else \
            np.load(os.path.join(V6, "submissions", f"cache_{w}", f"{w}_M22.npz"))
        for b in BR: A_[b]["arr"][w] = z[b].astype(np.float64)
    for b in BR:
        stem = re.sub(r"_MS\d$", "", b)
        c = [n for n in files if re.fullmatch(re.escape(stem) + r"(_s\d+)?", n) and "kag" in files[n] and "test" in files[n]]
        T = np.mean([np.load(files[n]["test"]) for n in c], 0)
        assert np.max(np.abs(T - A_[b]["arr"]["test"])) < 1e-5, f"không dựng lại được kag cho {b}"
        A_[b]["arr"]["kag"] = np.mean([np.load(files[n]["kag"]) for n in c], 0).astype(np.float64); A_[b]["seeds"] = len(c)
    return Y, S, A_, B_, loai


# ---------------------------------------------------------------------------------------------
# 3. Tối ưu bậc hai
# ---------------------------------------------------------------------------------------------
def ma_tran(kho, names, w, seg):
    return np.vstack([kho[n]["arr"][w][seg] for n in names])      # K × n


def bac_hai(kho, names, ws, Y, segs):
    """G, b, c trung bình theo kỳ (mỗi kỳ nặng như nhau): MSE(w) = wᵀGw − 2bᵀw + c."""
    K = len(names); G = np.zeros((K, K)); b = np.zeros(K); c = 0.0
    for w in ws:
        M = ma_tran(kho, names, w, segs[w]); y = Y[w][segs[w]]; n = len(y)
        G += M @ M.T / n; b += M @ y / n; c += y @ y / n
    return G / len(ws), b / len(ws), c / len(ws)


def giai(G, b, cach, lam):
    K = len(b); w0 = np.full(K, 1.0 / K)
    if cach == "EQ":
        return w0
    sc = 1.0 / max(np.trace(G) / K, 1e-12)                    # chuẩn hoá cho SLSQP
    Gs, bs, ls = G * sc, b * sc, lam * sc
    if cach == "NN":
        f = lambda w: w @ Gs @ w - 2 * bs @ w + ls * np.sum((w - w0) ** 2)
        j = lambda w: 2 * Gs @ w - 2 * bs + 2 * ls * (w - w0)
        r = minimize(f, w0, jac=j, method="SLSQP", bounds=[(0, 1)] * K,
                     constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(K)}],
                     options=dict(maxiter=1000, ftol=1e-14))
        w = np.clip(r.x, 0, None); return w / w.sum()
    # có dấu: w = u − v, u,v ∈ [0,B], Σu − Σv = 1, Σu + Σv ≤ S
    Bm, Sm = cach
    def f(x):
        w = x[:K] - x[K:]; return w @ Gs @ w - 2 * bs @ w + ls * np.sum((w - w0) ** 2)
    def j(x):
        w = x[:K] - x[K:]; g = 2 * Gs @ w - 2 * bs + 2 * ls * (w - w0); return np.concatenate([g, -g])
    x0 = np.concatenate([w0, np.zeros(K)])
    cons = [{"type": "eq", "fun": lambda x: x[:K].sum() - x[K:].sum() - 1,
             "jac": lambda x: np.concatenate([np.ones(K), -np.ones(K)])},
            {"type": "ineq", "fun": lambda x: Sm - x.sum(), "jac": lambda x: -np.ones(2 * K)}]
    r = minimize(f, x0, jac=j, method="SLSQP", bounds=[(0, Bm)] * (2 * K), constraints=cons,
                 options=dict(maxiter=2000, ftol=1e-14))
    w = r.x[:K] - r.x[K:]; return w / w.sum()


CACH = {"EQ": "EQ", "NN": "NN", "SG_B0.25_S1.5": (0.25, 1.5), "SG_B0.5_S2": (0.5, 2.0), "SG_B1_S3": (1.0, 3.0)}


def thanh_vien(kho, phan_doan):
    """Phân đoạn ngoài SCHOOL chỉ dùng mô hình toàn cục; phân đoạn SCHOOL dùng tất cả."""
    return [n for n in kho if phan_doan == "sch" or not kho[n]["chi_sch"]]


def du_bao(kho, wts, w, S):
    """Ghép dự báo hai phân đoạn, kẹp log1p ≥ 0 (sales ≥ 0)."""
    p = np.zeros(N_DONG)
    for pd_, seg in (("non", ~S[w]), ("sch", S[w])):
        names, ww = wts[pd_]; p[seg] = ww @ ma_tran(kho, names, w, seg)
    return np.maximum(p, 0)


def hoc(kho, ws, Y, S, cach, lam):
    wts = {}
    for pd_, segs in (("non", {w: ~S[w] for w in ws}), ("sch", {w: S[w] for w in ws})):
        names = thanh_vien(kho, pd_)
        if cach == "BEST1":                                   # mô hình đơn tốt nhất trên các kỳ trước
            G, b, c = bac_hai(kho, names, ws, Y, segs); mse = np.diag(G) - 2 * b + c
            ww = np.zeros(len(names)); ww[int(np.argmin(mse))] = 1
        else:
            G, b, _ = bac_hai(kho, names, ws, Y, segs); ww = giai(G, b, CACH[cach], lam)
        wts[pd_] = (names, ww)
    return wts


rmsle = lambda p, y: float(np.sqrt(np.mean((p - y) ** 2)))


# ---------------------------------------------------------------------------------------------
# 4. Chạy
# ---------------------------------------------------------------------------------------------
def main():
    print("== 1. Kiểm kê CSV", flush=True)
    inv, vec_kag = kiem_ke()
    Y, S, KA, KB, loai = nap_kho()

    # bản nộp nào khớp một thành viên kho (tức có dự báo ngoài mẫu val1/val2/test)?
    ung = {f"B:{n}": d["arr"]["kag"] for n, d in KB.items() if not d["chi_sch"]}
    ung.update({f"A:{n}": d["arr"]["kag"] for n, d in KA.items()})
    keys = list(ung); Mk = np.vstack([ung[k] for k in keys])
    khop = {}
    for h, (rel, v) in vec_kag.items():
        d = np.max(np.abs(Mk - v), 1); i = int(np.argmin(d))
        khop[h] = keys[i] if d[i] < 1e-4 else ""
    inv["co_du_bao_ngoai_mau"] = ""
    for i, r in inv.iterrows():
        if r.loai == "bai_nop_kag":
            inv.at[i, "co_du_bao_ngoai_mau"] = ("có: " + khop[r.bam]) if khop.get(r.bam) else "không"
        elif r.loai == "du_bao_ngoai_mau_co_nhan":
            inv.at[i, "co_du_bao_ngoai_mau"] = f"có ({r.ky})"
    inv.to_csv(os.path.join(OUT, "kiem_ke_csv.csv"), index=False)
    nop = inv[inv.loai == "bai_nop_kag"]
    print(f"  {len(inv)} CSV; {len(nop)} bài nộp kag hợp lệ, {nop.bam.nunique()} nội dung khác nhau; "
          f"{(inv.loai == 'bai_nop_kag_loi').sum()} bài nộp lỗi định dạng; "
          f"{sum(bool(v) for v in khop.values())} nội dung kag khớp thành viên kho có OOF")
    print("  CSV OOF có nhãn:", inv[inv.loai == "du_bao_ngoai_mau_co_nhan"][["tep", "ky"]].values.tolist())
    pd.DataFrame([dict(ten=k, ly_do=v) for k, v in sorted(loai.items())]).to_csv(os.path.join(OUT, "kho_B_bi_loai.csv"), index=False)
    print(f"  Kho A: {len(KA)} nhánh × {len(THU_TU)} kỳ; Kho B: {len(KB)} nhóm "
          f"({sum(d['chi_sch'] for d in KB.values())} chỉ SCHOOL), loại {len(loai)} tên")

    # mốc tham chiếu ngoài kho
    R0634 = {}
    for w in ("val1", "val2", "test"):
        o = pd.read_csv(os.path.join(V6, f"oof_{w}.csv")); R0634[w] = rmsle(np.log1p(o.pred.to_numpy(float)), Y[w])

    print("\n== 2. Chấm tiến theo thời gian", flush=True)
    co_nhan = [w for w in THU_TU if w not in BAT_THUONG]
    ky_dich = {"A": [w for w in co_nhan if co_nhan.index(w) >= 1],      # cần ≥1 kỳ học trước
               "B": ["val2", "test"]}
    kho = {"A": KA, "B": KB}
    hoc_tu = {"A": co_nhan, "B": ["val1", "val2", "test"]}
    bang = []
    for k in ("A", "B"):
        for t in ky_dich[k]:
            tr = [w for w in hoc_tu[k] if THU_TU.index(w) < THU_TU.index(t)]
            for c in ["EQ", "BEST1"] + [x for x in CACH if x != "EQ"]:
                wts = hoc(kho[k], tr, Y, S, c, A.lam); p = du_bao(kho[k], wts, t, S)
                bang.append(dict(kho=k, ky=t, hoc_tu="+".join(tr), cach=c, rmsle=rmsle(p, Y[t]),
                                 rmsle_ngoai_sch=rmsle(p[~S[t]], Y[t][~S[t]]), rmsle_sch=rmsle(p[S[t]], Y[t][S[t]]),
                                 tong_abs_w=float(np.abs(wts["non"][1]).sum())))
            print(f"  kho {k} {t:6s} xong", flush=True)
    bang = pd.DataFrame(bang)
    bang.to_csv(os.path.join(OUT, "ket_qua_theo_ky.csv"), index=False)

    rong = bang.pivot_table(index=["kho", "cach"], columns="ky", values="rmsle")
    rong = rong[[w for w in THU_TU if w in rong.columns]]
    print("\nRMSLE từng kỳ (trọng số học từ các kỳ trước):")
    print(rong.round(5).to_string())
    print("\nMốc nhóm 0,36634 (oof_*.csv): " + ", ".join(f"{w}={v:.5f}" for w, v in R0634.items()) +
          "  [chỉ test là ngoài mẫu tiến; val1/val2 học có dùng kỳ sau]")

    # 5. chọn cách & điều kiện xuất
    print("\n== 3. Quyết định", flush=True)
    quyet = []
    for k in ("A", "B"):
        sub = bang[bang.kho == k]; piv = sub.pivot(index="ky", columns="cach", values="rmsle")
        ung_cach = [c for c in CACH if c != "EQ"]
        c_best = min(ung_cach, key=lambda c: piv[c].mean())
        T = len(piv); can = max(2, int(np.ceil(0.5 * T + 1e-9)) if T > 2 else T)
        d_eq = piv[c_best] - piv["EQ"]; d_b1 = piv[c_best] - piv["BEST1"]
        ok = ((d_eq < 0).sum() >= can) and ((d_b1 < 0).sum() >= can) and d_eq.mean() < 0 and d_b1.mean() < 0
        if "test" in piv.index:
            d_r = piv.loc["test", c_best] - R0634["test"]
        else:
            d_r = np.nan
        quyet.append(dict(kho=k, cach=c_best, so_ky=T, can_thang=can, thang_EQ=int((d_eq < 0).sum()),
                          thang_BEST1=int((d_b1 < 0).sum()), TB_delta_EQ=d_eq.mean(), TB_delta_BEST1=d_b1.mean(),
                          delta_R0634_test=d_r, xuat=bool(ok)))
    quyet = pd.DataFrame(quyet); quyet.to_csv(os.path.join(OUT, "quyet_dinh.csv"), index=False)
    print(quyet.to_string(index=False))

    # tham chiếu V7 / C1 trên kỳ chấm
    REF = {"V7": P("ky_moi_phan_hoi_diem", "submissions", "V7_K_toi_uu_lai_lam1e-04_du_doan_0.36474.csv"),
           "C1": P("ky_moi_phan_hoi_diem", "phien_0812b", "submissions", "C1_V8_toi_uu_lai_kho_lam3e-05_du_kien_0.36468.csv")}
    refv = {}
    for nm, p in REF.items():
        if os.path.exists(p):
            df = pd.read_csv(p); assert not kiem_tra_dinh_dang(df)
            refv[nm] = np.log1p(df.set_index("id").sales.reindex(ID_KAG).to_numpy(float))
    # V7 nằm trong không gian kho B tới đâu? (bình phương tối thiểu Σw=1, theo phân đoạn)
    giai_thich = {}
    for nm, v in refv.items():
        res = np.zeros(N_DONG); eq = du_bao(KB, hoc(KB, ["test"], Y, S, "EQ", 0), "kag", S)
        for pd_, seg in (("non", ~SCH_KAG), ("sch", SCH_KAG)):
            names = thanh_vien(KB, pd_); M = ma_tran(KB, names, "kag", seg)
            G = M @ M.T; bb = M @ v[seg]; K = len(names)
            KKT = np.block([[G, np.ones((K, 1))], [np.ones((1, K)), np.zeros((1, 1))]])
            sol = np.linalg.lstsq(KKT, np.concatenate([bb, [1.0]]), rcond=None)[0][:K]
            res[seg] = v[seg] - sol @ M
        giai_thich[nm] = dict(rms_V_tru_EQ=rmsle(v, eq), rms_phan_du=float(np.sqrt(np.mean(res ** 2))),
                              ty_le_giai_thich=1 - np.mean(res ** 2) / np.mean((v - eq) ** 2))

    print("\n== 4. Xuất ứng viên", flush=True)
    xuat = []
    for _, q in quyet.iterrows():
        k = q.kho; wts = hoc(kho[k], hoc_tu[k], Y, S, q.cach, A.lam); p = du_bao(kho[k], wts, "kag", S)
        dong = dict(kho=k, cach=q.cach, hoc_tu="+".join(hoc_tu[k]))
        for nm, v in refv.items():
            dong[f"rms_log_khac_{nm}"] = rmsle(p, v)
        tw = pd.DataFrame([dict(phan_doan=pd_, mo_hinh=n, w=float(x)) for pd_, (ns, ww) in wts.items()
                           for n, x in zip(ns, ww) if abs(x) > 1e-6]).sort_values(["phan_doan", "w"], ascending=[True, False])
        tw.to_csv(os.path.join(OUT, f"trong_so_kho{k}_{q.cach}.csv"), index=False)
        if q.xuat:
            sub = pd.DataFrame({"id": ID_KAG, "sales": np.expm1(p)})
            loi = kiem_tra_dinh_dang(sub)
            if loi:
                dong["csv"] = "KHÔNG GHI: " + ";".join(loi)
            else:
                f = os.path.join(OUT, f"ung_vien_kho{k}_{q.cach}.csv"); sub.to_csv(f, index=False)
                lai = pd.read_csv(f); assert not kiem_tra_dinh_dang(lai) and len(lai) == N_DONG
                dong["csv"] = os.path.relpath(f, ROOT)
        else:
            dong["csv"] = "không xuất (chưa cải thiện qua nhiều kỳ)"
        xuat.append(dong)
    xuat = pd.DataFrame(xuat); xuat.to_csv(os.path.join(OUT, "ung_vien.csv"), index=False)
    print(xuat.to_string(index=False))
    print("\nV7/C1 so với không gian kho B trên kỳ chấm:")
    for nm, g in giai_thich.items():
        print(f"  {nm}: rms(V−TB đều)={g['rms_V_tru_EQ']:.4f}, rms phần ngoài kho={g['rms_phan_du']:.4f}, "
              f"kho giải thích {100 * g['ty_le_giai_thich']:.1f}% chênh lệch so với TB đều")
    json.dump(dict(R0634=R0634, giai_thich=giai_thich, lam=A.lam), open(os.path.join(OUT, "tham_chieu.json"), "w"), indent=1, ensure_ascii=False)
    print(f"\nĐã ghi kết quả vào {OUT}")


if __name__ == "__main__":
    main()
