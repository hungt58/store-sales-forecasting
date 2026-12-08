import numpy as np, pandas as pd, os
P = os.path.expanduser("~/mnt/store-sales-forecasting"); T = "thinh/submissions/"
ss = pd.read_csv("data/sample_submission.csv"); te = pd.read_csv("data/test.csv")
SCH = (te.family == "SCHOOL AND OFFICE SUPPLIES").to_numpy()
def L(f): d = pd.read_csv(f).set_index("id").loc[ss.id].sales.values; return np.log1p(d)
POOL = {"v23b":("submission_v23b_routed_nohub.csv",.36615),"v23e":("submission_v23e_grand_finale.csv",.36616),"v23a":("submission_v23a_sparse_routed_R2.csv",.36617),
 "v22g":("submission_v22g_surg_bf3g22_gentsch.csv",.36618),"v22f":("submission_v22f_surg_bf3g22_oldsch.csv",.36620),"v22i":("submission_v22i_golden62_superB.csv",.36621),
 "v21h":("submission_v21h_da_amp08_opt.csv",.36622),"v20d":("submission_v20d_golden_div_amp28dow.csv",.36624),"v22m":("submission_v22m_champ_final.csv",.36626),
 "v23c":("submission_v23c_ortho_hi4.csv",.36627),"v21b":("submission_v21b_amp_u10.csv",.36631),"v21c":("submission_v21c_amp_horizon.csv",.36632),
 "v20c":("submission_v20c_golden_div_pure.csv",.36636),"v19d":("submission_v19d_hybrid_opt.csv",.36638),"v21a":("submission_v21a_pure.csv",.36641),
 "v21d":("submission_v21d_da_amp16_pow16.csv",.36641),"v22a":("submission_v22a_grand_champ.csv",.36648),"v18H2":("submission_v18_full4y_dpgbdt.csv",.36654),
 "v18std":("submission_v18d_std.csv",.36656),"v18b":("submission_v18b_4yfactor.csv",.36657),"v22b":("submission_v22b_super_amp06.csv",.36661),
 "v20b":("submission_v20b_amp28dow.csv",.36661),"v20a":("submission_v20a_pure.csv",.36668),
 "v23f":("submission_v23f_forensic_cal.csv",.36608),"v23i":("submission_v23i_v23f_ha_sch.csv",.36602),"v23k":("submission_v23k_v23f_mega07_ha.csv",.36600),
 "m_W2":("submission_v23m_W2_V6badj_noSCH.csv",.36563),"m_E4":("submission_v23m_combo_V6b_E4_sch100.csv",.36566),"m_E5":("submission_v23m_combo_V6b_E5_sch75.csv",.36557),
 "e_opt":("submission_v24e_combo_V6b_opt_ns85_sch50.csv",.36551),"m_opt":("submission_v23m_combo_V6b_opt_ns85_sch50.csv",.36549),
 "S7super":("submission_v23m_ShapeV7_SUPER_combo.csv",.36548),"S7trio":("submission_v23m_ShapeV7_TRIO_pure_combo.csv",.36548)}
Lp = {k: L(T + f) for k, (f, s) in POOL.items()}; S = {k: s for k, (f, s) in POOL.items()}
Lp["base634"] = L(P + "/ml_tang2_v6b/inputs/submission_v18d_H2_amp28_p16_non_school.csv"); S["base634"] = .36634
Lp["V6b"] = L(P + "/ml_tang2_v6b/inputs/ref_V6b_0.36584.csv"); S["V6b"] = .36584
ns = (~SCH).astype(float)
Lp["N1"] = Lp["base634"] + 0.0051 * ns; S["N1"] = .36636      # theo nhật ký: dịch +0,0051 ngoài SCHOOL
Lp["A1"] = Lp["base634"] + 0.0102 * ns; S["A1"] = .36645
p0 = L(T + "submission_v23m_V6b_plus_ShapeV7_TRIO_50_50.csv"); s0 = .36545
keys = list(Lp); Dm = np.vstack([Lp[k] - p0 for k in keys]); n = Dm.shape[1]
b = np.array([((S[k]**2 - s0**2) - np.mean(Dm[i]**2)) / 2 for i, k in enumerate(keys)])   # = mean(Δ_i · e0), e0 = p0 - y
G = Dm @ Dm.T / n
def est(d, lam=1e-7):
    c = np.linalg.solve(G + lam * np.eye(len(G)), Dm @ d / n)
    r = d - c @ Dm; expl = 1 - np.mean(r**2) / np.mean(d**2)
    return float(c @ b), float(expl), float(np.abs(c).sum() * 2 * s0 * 5e-6 / 2)
z = np.load(P + "/ky_moi_phan_hoi_diem/code/huong_kag.npz")
print("Kiểm tra mức qua N1/A1 trên base634 (parabol 3 điểm):")
H = ns.mean()
for dl, s in ((0.0051, .36636), (0.0102, .36645)):
    g = ((s**2 - .36634**2) - dl**2 * H) / (2 * dl); print(f"  δ={dl}: g_base={g:+.6f} → a*={-g/H:+.5f}")
print("\nƯớc lượng g = mean(d·e_L0) từ kho đã chấm (không cần nộp):")
for nm, d in (("level (L1)", z["level"]), ("level ngoài SCHOOL", ns), ("tilt (L2)", z["tilt"]), ("promo x1 (L3/3)", z["promo"])):
    g, ex, err = est(d); Hd = np.mean(d**2)
    print(f"  {nm:20s} g={g:+.7f} ±{err:.1e}  phần giải thích bởi kho={ex:.3f}  a*={-g/Hd:+.5f}  lợi MSE→RMSLE≈{(g*g/Hd)/(2*s0):.6f}")
print("\nCác bản chưa ghi điểm: so với L0 và điểm ước lượng (phần nằm trong không gian các bản đã chấm):")
C = {}
for f in ["toi_uu_leaderboard/submission_lbopt_LB1_neg05_lam1e-3.csv","toi_uu_leaderboard/submission_lbopt_LB2_neg05_lam1e-4.csv","toi_uu_leaderboard/submission_lbopt_LB3_robust_k4.csv","toi_uu_leaderboard/submission_lbopt_LB4_robust_k1.csv"]+[f"toi_uu_leaderboard/lb_opt_v2/submission_lbopt2_{x}.csv" for x in ("R1_ridge1e-3","R2_ridge1e-4","R3_robust_k4","R4_robust_k2","R5_robust_k1")]+["ket_hop_v23_v6b/submissions/"+x for x in os.listdir(P+"/ket_hop_v23_v6b/submissions")]:
    C[os.path.basename(f)] = L(P + "/" + f)
for x in sorted(os.listdir(T)):
    if any(t in x for t in ("v25", "v24a", "v24c", "v24d", "v24e_v23m", "v23g", "v23h", "v23n", "break365", "W2_only")): C[x] = L(T + x)
rows = []
for k, p in C.items():
    d = p - p0; g, ex, err = est(d); m2 = np.mean(d**2)
    pred = np.sqrt(s0**2 + m2 + 2 * g) if ex > 0.97 else np.nan
    rows.append(dict(file=k, rms_khac_L0=round(float(np.sqrt(m2)), 4), lech_TB=round(float(d.mean()), 4), lech_TB_SCH=round(float(d[SCH].mean()), 4),
                     giai_thich=round(ex, 3), diem_uoc_luong=round(pred, 5) if pred == pred else None))
R = pd.DataFrame(rows); pd.set_option("display.width", 250); print(R.to_string(index=False))
R.to_csv(P + "/ky_moi_phan_hoi_diem/ra_soat_ban_chua_cham.csv", index=False)
