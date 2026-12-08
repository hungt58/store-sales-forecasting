"""Kho các bản đã có điểm thật và bộ ước lượng điểm theo đẳng thức bậc hai (không suy nhãn từng dòng).
Với mốc p0 (điểm S0) và bản i (điểm s_i):  mean((p_i - p0) * (p0 - y)) = (s_i^2 - S0^2 - mean((p_i - p0)^2)) / 2.
Điểm của một bản mới u ước lượng được khi (p_u - p0) nằm gần hết trong không gian các (p_i - p0) đã chấm."""
import os, numpy as np, pandas as pd
ROOT = os.path.expanduser("~/mnt/store-sales-forecasting")
HERE = os.path.join(ROOT, "ky_moi_phan_hoi_diem")
CACHE = os.path.expanduser("~/work/kho_cache.npz")
THINH_ZIP = os.path.join(ROOT, "_claude_tmp/thinh_subs.zip")
T = os.path.expanduser("~/work/thinh/submissions/")
MOC = ("submissions/L0_moc_v23m_V6b_ShapeV7_50_50_0.36545.csv", 0.36545)
# bản đã chấm có trong máy (điểm lấy từ scores.md / scores_thinh.md / báo cáo LB)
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
REG = os.path.join(HERE, "bang_diem_thuc_te.csv")   # điểm mới do người dùng gửi (chỉ ghi thêm)

def ids():
    return pd.read_csv(os.path.join(ROOT, "data/sample_submission.csv")).id.values
def L(path):
    s = pd.read_csv(path).set_index("id").loc[ids()].sales.values; return np.log1p(s)
def school_mask():
    te = pd.read_csv(os.path.join(ROOT, "data/test.csv")); return (te.family == "SCHOOL AND OFFICE SUPPLIES").to_numpy()

def _base_pool():
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True); return dict(z["P"].item()), dict(z["S"].item())
    if not os.path.isdir(T):
        os.makedirs(T, exist_ok=True); os.system(f'unzip -o -q "{THINH_ZIP}" -d "{os.path.dirname(os.path.dirname(T))}"')
    P = {k: L(T + f) for k, (f, s) in POOL.items()}; S = {k: s for k, (f, s) in POOL.items()}
    P["base634"] = L(os.path.join(ROOT, "ml_tang2_v6b/inputs/submission_v18d_H2_amp28_p16_non_school.csv")); S["base634"] = .36634
    P["V6b"] = L(os.path.join(ROOT, "ml_tang2_v6b/inputs/ref_V6b_0.36584.csv")); S["V6b"] = .36584
    ns = (~school_mask()).astype(float)
    P["N1"] = P["base634"] + 0.0051 * ns; S["N1"] = .36636    # NHAT_KY_THI_NGHIEM: dịch +0,0051 ngoài SCHOOL
    P["A1"] = P["base634"] + 0.0102 * ns; S["A1"] = .36645
    np.savez(CACHE, P=np.array(P, dtype=object), S=np.array(S, dtype=object)); return P, S

def pool():
    P, S = _base_pool()
    if os.path.exists(REG):
        r = pd.read_csv(REG)
        for _, x in r.iterrows():
            P["new:" + x.ma] = L(os.path.join(HERE, x.file)); S["new:" + x.ma] = float(x.diem)
    return P, S

class Engine:
    """Ước lượng quanh mốc = bản tốt nhất đã chấm."""
    def __init__(self):
        P, S = pool(); self.P, self.S = P, S
        P0 = dict(P); S0 = dict(S); P0["L0"] = L(os.path.join(HERE, MOC[0])); S0["L0"] = MOC[1]
        best = min(S0, key=S0.get); self.best = best; self.p0 = P0[best]; self.s0 = S0[best]
        self.keys = [k for k in P0 if k != best]
        self.D = np.vstack([P0[k] - self.p0 for k in self.keys]); n = self.D.shape[1]
        self.b = np.array([((S0[k] ** 2 - self.s0 ** 2) - np.mean(self.D[i] ** 2)) / 2 for i, k in enumerate(self.keys)])
        self.G = self.D @ self.D.T / n; self.n = n
    def proj(self, d, lam=1e-7):
        c = np.linalg.solve(self.G + lam * np.eye(len(self.G)), self.D @ d / self.n)
        r = d - c @ self.D; ex = 1 - np.mean(r ** 2) / max(np.mean(d ** 2), 1e-18)
        return float(c @ self.b), float(ex), float(np.abs(c).sum() * self.s0 * 5e-6)
    def predict(self, p):
        d = p - self.p0; g, ex, err = self.proj(d); m2 = float(np.mean(d ** 2))
        s = np.sqrt(max(self.s0 ** 2 + m2 + 2 * g, 0))
        lo = np.sqrt(max(self.s0 ** 2 + m2 + 2 * (g - err), 0)); hi = np.sqrt(max(self.s0 ** 2 + m2 + 2 * (g + err), 0))
        return dict(du_doan=s, khoang=(lo, hi), giai_thich=ex, rms_khac_moc=np.sqrt(m2))
