import sys, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/work/combo"); from lb_pool import POOL
T = "/home/claude/work/lb2/submissions/"
POOL["E4"] = ("/mnt/user-data/outputs/combo_subs/submission_combo_E4_avg_V6b_W2_schV23.csv", 0.36577)
NEW = {"v23f": ("submission_v23f_forensic_cal.csv", 0.36608), "v23i": ("submission_v23i_v23f_ha_sch.csv", 0.36602), "v23k": ("submission_v23k_v23f_mega07_ha.csv", 0.36600),
       "m_W2": ("submission_v23m_W2_V6badj_noSCH.csv", 0.36563), "m_E4": ("submission_v23m_combo_V6b_E4_sch100.csv", 0.36566),
       "m_E5": ("submission_v23m_combo_V6b_E5_sch75.csv", 0.36557), "e_opt": ("submission_v24e_combo_V6b_opt_ns85_sch50.csv", 0.36551),
       "m_opt": ("submission_v23m_combo_V6b_opt_ns85_sch50.csv", 0.36549), "S7super": ("submission_v23m_ShapeV7_SUPER_combo.csv", 0.36548),
       "S7trio": ("submission_v23m_ShapeV7_TRIO_pure_combo.csv", 0.36548), "S7_5050": ("submission_v23m_V6b_plus_ShapeV7_TRIO_50_50.csv", 0.36545)}
for k, (f, s) in NEW.items(): POOL[k] = (T + f, s)
def load():
    ss = pd.read_csv("/home/claude/work/cal/data/sample_submission.csv")
    L = {k: np.log1p(pd.read_csv(f).set_index("id").loc[ss.id].sales.values) for k, (f, _) in POOL.items()}
    return L, {k: s ** 2 for k, (_, s) in POOL.items()}, ss
