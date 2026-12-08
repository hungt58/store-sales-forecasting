"""Kiểm tra độc lập mọi CSV dự báo (trên đĩa và trong các zip) so với data/sample_submission.csv.
Không đọc/chạy submit.py, check.py. Chỉ đọc thành viên .csv trong zip. Xuất bảng tóm tắt, không in dữ liệu từng dòng."""
import os, io, sys, zipfile, hashlib, numpy as np, pandas as pd
ROOT = os.path.expanduser("~/mnt/store-sales-forecasting"); OUT = os.path.join(ROOT, "ky_moi_phan_hoi_diem/phien_0812b")
CACHE = os.path.expanduser("~/work/logp_cache.npz")
ss = pd.read_csv(os.path.join(ROOT, "data/sample_submission.csv")); SID = ss.id.to_numpy(); N = len(SID)
SKIP_DIRS = {".git", "data", "catboost_info", "__pycache__", "cache_p17j"}
BAN = {"submit.py", "check.py"}
def disk_csvs():
    for d, ds, fs in os.walk(ROOT):
        ds[:] = [x for x in ds if x not in SKIP_DIRS and not x.startswith("cache_")]
        for f in fs:
            if f in BAN or not f.endswith(".csv"): continue
            p = os.path.join(d, f)
            with open(p, "rb") as fh: head = fh.readline(200)
            if b"sales" in head.lower() or head.lower().startswith(b"id"): yield os.path.relpath(p, ROOT), open(p, "rb").read()
def zip_csvs():
    for z in ["_tam_cho_claude.zip", "_claude_tmp/thinh_subs.zip", "_claude_tmp/lb_opt_v2.zip", "ket_hop_v23_v6b.zip", "ml_tang2_v6b.zip"]:
        zf = zipfile.ZipFile(os.path.join(ROOT, z))
        for i in zf.infolist():
            if not i.filename.endswith(".csv") or os.path.basename(i.filename) in BAN: continue
            b = zf.read(i.filename); head = b[:200].split(b"\n")[0]
            if b"sales" in head.lower() or head.lower().startswith(b"id"): yield f"{z}::{i.filename}", b
def check(b):
    r = {}; head = b.split(b"\n", 1)[0].decode("utf-8", "replace").strip().lstrip("﻿")
    r["tieu_de"] = head; r["tieu_de_ok"] = head == "id,sales"
    try: s = pd.read_csv(io.BytesIO(b))
    except Exception as e: r["loi"] = f"không đọc được: {e}"; return r, None
    if not {"id", "sales"} <= set(s.columns): r["loi"] = "thiếu cột id/sales"; return r, None
    r["so_dong"] = len(s); idn = pd.to_numeric(s.id, errors="coerce")
    r["id_lap"] = int(idn.duplicated().sum()); r["id_thieu_so_voi_mau"] = int(len(set(SID) - set(idn.dropna().astype(np.int64))))
    r["id_thua"] = int(len(set(idn.dropna().astype(np.int64)) - set(SID)))
    r["dung_thu_tu_mau"] = bool(len(s) == N and (idn.to_numpy() == SID).all())
    v = pd.to_numeric(s.sales, errors="coerce").to_numpy(float)
    r["khong_phai_so"] = int(np.isnan(v).sum()); r["vo_cung"] = int(np.isinf(v).sum()); r["am"] = int((v < 0).sum())
    r["hop_le"] = bool(r["tieu_de_ok"] and r["so_dong"] == N and r["id_lap"] == 0 and r["id_thieu_so_voi_mau"] == 0 and r["id_thua"] == 0 and r["khong_phai_so"] == 0 and r["vo_cung"] == 0 and r["am"] == 0)
    lp = None
    if r["id_lap"] == 0 and r["id_thieu_so_voi_mau"] == 0 and r["so_dong"] == N:
        lp = np.log1p(np.clip(pd.Series(v, index=idn.astype(np.int64)).loc[SID].to_numpy(), 0, None))
    return r, lp
rows, M = [], {}
for name, b in list(disk_csvs()) + list(zip_csvs()):
    r, lp = check(b); r["tep"] = name; r["sha1"] = hashlib.sha1(b).hexdigest()[:12]; rows.append(r)
    if lp is not None: M[name] = lp.astype(np.float32)
df = pd.DataFrame(rows)
# bản sao giống hệt nội dung
first = {}; df["trung_noi_dung_voi"] = ""
for i, r in df.iterrows():
    if r.sha1 in first: df.at[i, "trung_noi_dung_voi"] = first[r.sha1]
    else: first[r.sha1] = r.tep
np.savez_compressed(CACHE, names=np.array(list(M)), X=np.vstack(list(M.values())))
df.to_csv(os.path.join(OUT, "kiem_tra_dinh_dang_tat_ca.csv"), index=False)
print("tổng", len(df), "| hợp lệ", int(df.hop_le.fillna(False).sum()), "| trên đĩa", int((~df.tep.str.contains('::')).sum()), "| trong zip", int(df.tep.str.contains('::').sum()), "| nội dung khác nhau", df.sha1.nunique())
bad = df[~df.hop_le.fillna(False).astype(bool)]
for _, r in bad.iterrows():
    msg = []
    for k in ["loi"]: 
        if k in r and isinstance(r[k], str): msg.append(r[k])
    if not r.get("tieu_de_ok", True): msg.append(f"tiêu đề '{r.tieu_de[:40]}'")
    for k, t in [("so_dong", "dòng"), ("id_lap", "id lặp"), ("id_thieu_so_voi_mau", "id thiếu"), ("id_thua", "id thừa"), ("khong_phai_so", "không phải số"), ("vo_cung", "inf"), ("am", "âm")]:
        if k in r and pd.notna(r[k]) and ((k == "so_dong" and r[k] != N) or (k != "so_dong" and r[k] > 0)): msg.append(f"{t}={int(r[k])}")
    print("LỖI", r.tep, "|", "; ".join(msg))
print("hợp lệ nhưng khác thứ tự mẫu:", int((df.hop_le.fillna(False).astype(bool) & ~df.dung_thu_tu_mau.fillna(False).astype(bool)).sum()))
