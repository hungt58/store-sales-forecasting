"""Nạp 22 nhánh nền (log1p) + nhãn cho 8 kỳ 16 ngày có nhãn và kỳ chấm (kag). Chỉ đọc, không ghi vào thư mục gốc."""
import os, re, json, glob, collections, numpy as np, pandas as pd
ROOT = os.path.expanduser("~/mnt/store-sales-forecasting"); V6 = os.path.join(ROOT, "ml_tang2_v6b")
B = json.load(open(os.path.join(V6, "branches.json")))
# theo thứ tự thời gian
WINS = ["p16c", "p16a", "p16b", "p17h2", "p17h1", "val1", "val2", "test"]
CACHE = os.path.expanduser("~/work/cua_so.npz")
def _meta_M(w):
    if w in ("val1", "val2", "test"):
        m = pd.read_csv(os.path.join(V6, f"meta_{w}.csv"), parse_dates=["date"]); z = np.load(os.path.join(V6, f"br_{w}.npz"))
    else:
        d = os.path.join(V6, f"submissions/cache_{w}"); m = pd.read_csv(f"{d}/{w}_meta.csv", parse_dates=["date"]); z = np.load(f"{d}/{w}_M22.npz")
    return m, np.vstack([z[b] for b in B]).astype(np.float32)
def _kag():
    files = collections.defaultdict(dict)
    for p in glob.glob(os.path.join(ROOT, "submissions/cache_v*/*.npy")):
        w, name = os.path.basename(p)[:-4].split("_", 1); files[name][w] = p
    rows = []
    for b in B:
        stem = re.sub(r"_MS\d$", "", b); c = [n for n in files if re.fullmatch(re.escape(stem) + r"(_s\d+)?", n)]
        T = np.mean([np.load(files[x]["test"]) for x in c], 0); assert np.max(np.abs(T - np.load(os.path.join(V6, "br_test.npz"))[b])) < 1e-5, b
        rows.append(np.mean([np.load(files[x]["kag"]) for x in c], 0))
    te = pd.read_csv(os.path.join(ROOT, "data/test.csv"), parse_dates=["date"])
    return te, np.vstack(rows).astype(np.float32)
def load():
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True); return z["D"].item()
    D = {}
    for w in WINS + ["kag"]:
        m, M = _kag() if w == "kag" else _meta_M(w)
        h = ((m.date - m.date.min()).dt.days + 1).to_numpy()
        D[w] = dict(M=M, y=(np.log1p(m.sales.to_numpy()) if "sales" in m else None), fam=m.family.astype(str).to_numpy(),
                    h=h, store=m.store_nbr.to_numpy(), date=m.date.min().date().isoformat(), key=(m.date.dt.strftime("%Y%m%d") + "_" + m.store_nbr.astype(str) + "_" + m.family).to_numpy())
    os.makedirs(os.path.dirname(CACHE), exist_ok=True); np.savez(CACHE, D=np.array(D, dtype=object)); return D
if __name__ == "__main__":
    D = load()
    for w, d in D.items():
        r = "" if d["y"] is None else f"TB đều 22 nhánh RMSLE={np.sqrt(np.mean((d['M'].mean(0) - d['y']) ** 2)):.5f}"
        print(w, d["date"], d["M"].shape, r)
    te = pd.read_csv(os.path.join(ROOT, "data/test.csv")); k = (pd.to_datetime(te.date).dt.strftime("%Y%m%d") + "_" + te.store_nbr.astype(str) + "_" + te.family).to_numpy()
    print("thứ tự kag khớp test.csv:", bool((k == D["kag"]["key"]).all()))
