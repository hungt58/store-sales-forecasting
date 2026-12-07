"""CHẨN ĐOÁN (không dùng để nộp): trần cải thiện của 22 nhánh và mức có thể học được.
A. Oracle trong mẫu: trọng số LS toàn cục / theo họ / theo chuỗi-chọn-1-nhánh / theo dòng.
B. Chọn nhánh theo chuỗi có BỀN qua kỳ không: chọn bằng sai số các kỳ khác (LOWO) → chấm kỳ đích.
C. Mang phần dư mức chuỗi sang kỳ liền sau (p16c→p16a→p16b, val1→val2→test), β co, LOWO theo cặp."""
import pickle, numpy as np, pandas as pd
z = pickle.load(open("pp/ml/frames_ml.pkl", "rb")); fr = z["frames"]; B = z["B"]
W = ["p16c", "p16a", "p16b", "p17h2", "p17h1", "val1", "val2", "test", "p15b"]
def rm(a): return float(np.sqrt(np.mean(a ** 2)))
D = {}
for w in W:
    f, M = fr[w]; m = f.clean.values
    D[w] = dict(y=f.ly.values[m], pb=np.maximum(f.pb.values, 0)[m], M=np.maximum(M[:, m], 0), fam=f.family.values[m],
                ser=(f.store_nbr.astype(str) + "|" + f.family).values[m])
rows = []
for w in W:
    d = D[w]; y, pb, M = d["y"], d["pb"], d["M"]; X = (M - pb).T
    b = np.linalg.lstsq(X, y - pb, rcond=None)[0]; o1 = rm(y - pb - X @ b)
    o2 = np.empty_like(y)
    for fm in np.unique(d["fam"]):
        s = d["fam"] == fm; bb = np.linalg.lstsq(X[s], (y - pb)[s], rcond=None)[0]; o2[s] = pb[s] + X[s] @ bb
    E = pd.DataFrame(((M - y) ** 2).T); E["ser"] = d["ser"]; se = E.groupby("ser").mean()
    best = se.values.argmin(1); bm = dict(zip(se.index, best)); pick = np.array([bm[s] for s in d["ser"]])
    o3 = M[pick, np.arange(len(y))]
    o5 = M[np.abs(M - y).argmin(0), np.arange(len(y))]
    best1 = min(rm(y - M[i]) for i in range(len(B)))
    rows.append(dict(win=w, pb=rm(y - pb), best_single=best1, O1_LS_global=o1, O2_LS_family=rm(y - o2), O3_series_pick=rm(y - o3), O5_row_oracle=rm(y - o5)))
A = pd.DataFrame(rows).set_index("win"); print("A. ORACLE TRONG MẪU (RMSLE):"); print(A.round(5).to_string())
print("Δ so với pb:"); print(A.sub(A.pb, axis=0).drop(columns="pb").round(5).to_string())

# B. chọn nhánh theo chuỗi bằng các kỳ khác
print("\nB. CHỌN NHÁNH/CHUỖI NGOÀI MẪU (shrink: TB sai số các kỳ khác, chỉ đổi nếu tốt hơn pb rõ):")
SE = {}
for w in W:
    d = D[w]; E = pd.DataFrame(np.vstack([(d["M"] - d["y"]) ** 2, (d["pb"] - d["y"]) ** 2]).T); E["ser"] = d["ser"]; SE[w] = E.groupby("ser").mean()
for w in ["p16a", "p16b", "p17h1", "val1", "val2", "test"]:
    others = [x for x in W if x != w and x != "p15b"]
    S = sum(SE[x] for x in others) / len(others)      # cột 0..21 nhánh, 22 = pb
    d = D[w]; res = {}
    for marg in (0.0, 0.01, 0.03):
        gain = S[22].values[:, None] - S.values[:, :22]; bi = gain.argmax(1); ok = gain.max(1) > marg
        mp = {s: (bi[i] if ok[i] else -1) for i, s in enumerate(S.index)}
        pk = np.array([mp.get(s, -1) for s in d["ser"]]); q = np.where(pk >= 0, d["M"][np.maximum(pk, 0), np.arange(len(pk))], d["pb"])
        # mềm: trộn 50/50
        q2 = np.where(pk >= 0, 0.5 * q + 0.5 * d["pb"], d["pb"])
        res[f"m{marg}"] = (round(rm(d["y"] - q) - rm(d["y"] - d["pb"]), 6), round(rm(d["y"] - q2) - rm(d["y"] - d["pb"]), 6), round((pk >= 0).mean(), 3))
    print(w, res)

# C. mang phần dư mức chuỗi sang kỳ sau
print("\nC. MANG PHẦN DƯ MỨC CHUỖI SANG KỲ LIỀN SAU:")
P = [("p16c", "p16a"), ("p16a", "p16b"), ("val1", "val2"), ("val2", "test")]
def lev(w):
    d = D[w]; r = pd.Series(d["y"] - d["pb"]).groupby(d["ser"]).mean(); return r - r.mean()
pairs = {}
for a, b_ in P:
    la = lev(a); d = D[b_]; x = la.reindex(d["ser"]).fillna(0).values
    rb = d["y"] - d["pb"]; pairs[(a, b_)] = (x, rb)
    lb = lev(b_); com = la.index.intersection(lb.index)
    print(f"{a}->{b_}: corr mức chuỗi = {np.corrcoef(la[com], lb[com])[0, 1]:+.3f}")
for k in P:
    tr = [p for p in P if p != k]; X = np.concatenate([pairs[p][0] for p in tr]); R = np.concatenate([pairs[p][1] - pairs[p][1].mean() for p in tr])
    beta = (X @ R) / (X @ X); x, rb = pairs[k]; d = D[k[1]]
    print(k, "β", round(beta, 3), "Δ", round(rm(d["y"] - np.maximum(d["pb"] + beta * x, 0)) - rm(d["y"] - d["pb"]), 6))
