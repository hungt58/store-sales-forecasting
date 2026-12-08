"""Kho các submission đã có điểm Public LB (chỉ dùng điểm + chênh lệch giữa chính các file của mình, không suy nhãn)."""
import numpy as np, pandas as pd
O = "/mnt/user-data/outputs/"; M = O + "ml_subs/"; C = O + "combo_subs/"; T = "/home/claude/work/v23/submissions/"; K = O + "kag_pp/"
POOL = {
 "E1": (C + "submission_combo_E1_avg_V6b_W1.csv", 0.36565), "V6b": (M + "submission_v18d_ml_V6b_V6plusV3c_a060.csv", 0.36584),
 "V3c": (M + "submission_v18d_ml_V3c_top5_a060.csv", 0.36585), "V6a": (M + "submission_v18d_ml_V6a_shapefeat_a060.csv", 0.36586),
 "W1": (C + "submission_combo_W1_v23b_V6badj_oldfeat_a060_noSCH.csv", 0.36586), "V2a": (M + "submission_v18d_ml_V2a_top5_a040.csv", 0.36598),
 "V2d": (M + "submission_v18d_ml_V2d_top5_plus_R1_a040.csv", 0.36601), "V5b": (M + "submission_v18d_ml_V5b_lvl_l020_cen.csv", 0.36606),
 "R1": (M + "submission_v18d_ml_R1_winser_a040.csv", 0.36608), "R6": (M + "submission_v18d_ml_R6_top5_winser_a030.csv", 0.36614),
 "v23b": (T + "submission_v23b_routed_nohub.csv", 0.36615), "v23e": (T + "submission_v23e_grand_finale.csv", 0.36616),
 "v23a": (T + "submission_v23a_sparse_routed_R2.csv", 0.36617), "v22g": (T + "submission_v22g_surg_bf3g22_gentsch.csv", 0.36618),
 "v22f": (T + "submission_v22f_surg_bf3g22_oldsch.csv", 0.36620), "v22i": (T + "submission_v22i_golden62_superB.csv", 0.36621),
 "v21h": (T + "submission_v21h_da_amp08_opt.csv", 0.36622), "v20d": (T + "submission_v20d_golden_div_amp28dow.csv", 0.36624),
 "v22m": (T + "submission_v22m_champ_final.csv", 0.36626), "v23c": (T + "submission_v23c_ortho_hi4.csv", 0.36627),
 "v21b": (T + "submission_v21b_amp_u10.csv", 0.36631), "v21c": (T + "submission_v21c_amp_horizon.csv", 0.36632),
 "base634": (O + "submission_v18d_H2_amp28_p16_non_school.csv", 0.36634), "N1": (K + "submission_v18d_pp_N1_hol_k025.csv", 0.36636),
 "amp28dow": (O + "submission_v18d_H2_amp28dow_p16_non_school.csv", 0.36636), "v20c": (T + "submission_v20c_golden_div_pure.csv", 0.36636),
 "v19d": (T + "submission_v19d_hybrid_opt.csv", 0.36638), "a015": (O + "submission_v18d_H2_amp28_a015_p16_non_school.csv", 0.36639),
 "v21a": (T + "submission_v21a_pure.csv", 0.36641), "v21d": (T + "submission_v21d_da_amp16_pow16.csv", 0.36641),
 "amp28": (O + "submission_v18d_H2_amp28_a010.csv", 0.36645), "A1": (K + "submission_v18d_pp_A1_hol_k050.csv", 0.36645),
 "B9": (O + "submission_v18d_H2_amp28_p16_sdow_a0030_thu_nghiem.csv", 0.36647), "v22a": (T + "submission_v22a_grand_champ.csv", 0.36648),
 "v18H2": (T + "submission_v18_full4y_dpgbdt.csv", 0.36654), "v18std": (T + "submission_v18d_std.csv", 0.36656),
 "v18b": (T + "submission_v18b_4yfactor.csv", 0.36657), "l2_002": (O + "submission_v18d_H2_l2_0.02.csv", 0.36659),
 "p16ab": (O + "submission_v18d_H2_amp28_p16ab_non_school.csv", 0.36659), "v22b": (T + "submission_v22b_super_amp06.csv", 0.36661),
 "v20b": (T + "submission_v20b_amp28dow.csv", 0.36661), "v20a": (T + "submission_v20a_pure.csv", 0.36668),
}
def load():
    ss = pd.read_csv("/home/claude/work/cal/data/sample_submission.csv")
    L = {k: np.log1p(pd.read_csv(f).set_index("id").loc[ss.id].sales.values) for k, (f, _) in POOL.items()}
    S = {k: s ** 2 for k, (_, s) in POOL.items()}; return L, S, ss
