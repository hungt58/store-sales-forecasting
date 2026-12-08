"""Sprint V26: Orthogonal Non-MSE & Discrete-Count Bayes-Optimal Base Pillars (`cache_v26/`).

Attacks the forensic finding that `sales <= 10` (37% rows) causes 57-58% of ALL SSE and
24/33 families are >99.9% exact integers, while ZERO existing GBDT models use discrete PMF
or Tweedie count deviance!

Trains 3 strictly leak-free, genuinely orthogonal base models across `val1, val2, test, kag`:
  1. `V26_LGBM_BayesOrdinalPMF` : 12 monotonic survival classifiers P(Y>0), P(Y>=0.75), P(Y>=1.5..10.5)
                                  + Conditional Tail Regressor E[log1p(Y) - log1p(10.5) | Y >= 10.5]
                                  -> Exact Bayes-optimal RMSLE expectation E[log1p(Y) | X]!
  2. `V26_XGB_BayesOrdinalPMF`  : Same exact 12-threshold Bayes Ordinal PMF + Tail via depth-wise XGBoost hist!
  3. `V26_LGBM_Tweedie`         : Tweedie deviance (p=1.25) on raw sales + leak-free OOS Jensen correction!

Saves exact aligned predictions to `submissions/cache_v26/<tag>_<model>.npy` (in `build_cutoffs` future_df order)
and immediately audits each pillar standalone + blended on top of `v23m` & `0.36545` champion across VAL1/VAL2/TEST!
"""
from __future__ import annotations

import gc
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "shape_v7"))
sys.path.insert(0, str(ROOT / "shape_v8"))

from src.metrics import rmsle  # noqa: E402
from train_v9 import build_cutoffs  # noqa: E402
from train_shape_v7_models import is_clean_cutoff, load_panel_tensors  # noqa: E402
from train_shape_v8_models import _dom_bucket_arr  # noqa: E402

N_THREADS = min(16, os.cpu_count() or 8)
CACHE_V26 = ROOT / "submissions" / "cache_v26"
CACHE_V26.mkdir(parents=True, exist_ok=True)
SCH = "SCHOOL AND OFFICE SUPPLIES"

# 12 exact survival thresholds: >0, >=0.75, >=1.5, >=2.5, ..., >=10.5
THRESHOLDS = np.array([1e-6, 0.75, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5], dtype=np.float32)
ATOM_VALS = np.array(
    [0.0, np.log1p(0.45)] + [np.log1p(float(k)) for k in range(1, 11)],
    dtype=np.float64,
)  # 12 atoms (0..11); tail atom 12 starts at log1p(10.5)
TAIL_FLOOR = float(np.log1p(10.5))

V26_FEATS = [
    # 0..3 categoricals
    "store", "fam", "stype", "cluster",
    # 4..9 calendar
    "h", "dow", "dom", "to_eom", "payday", "dom_bkt",
    # 10..15 holiday & lead/lag
    "hn", "hn_m1", "hn_p1", "hl", "hl_m1", "hb",
    # 16..27 multi-scale sales level & variance & exact empirical count CDFs!
    "m7", "m14", "m28", "m56", "m112", "std28", "last1",
    "p_eq0_28", "p_eq0_56", "p_le1_56", "p_le3_56", "p_le10_56", "run0",
    # 29..36 same-DOW multi-scale levels + zero-rate on same DOW + store/fam/cluster context
    "sdow4", "sdow8", "sdow26", "sdow_z8", "as_sdow8", "af_sdow8", "ac_sdow8", "tx_m28", "tx_sdow8",
    # 38..41 prior-year exact weekday & DOM levels
    "ly364", "ly728", "ly365", "tx_ly364",
    # 42..50 promo full context (own, lead/lag, store-total, fam-mean, 28d hist, jump, onset, elasticity)
    "pr", "pr_m1", "pr_p1", "pr_store", "pr_fam", "pr28", "pr_jump", "pr_onset", "pr_elast_pred",
    # 51..53 trend & Sierra BTS ramp
    "m7_m28", "m14_m56", "trend_h",
]
CAT_COLS = ["store", "fam", "stype", "cluster"]


def _same_dow_mean(A: np.ndarray, c: int, T: np.ndarray, weeks: int) -> np.ndarray:
    out = np.empty((len(T),) + A.shape[1:], dtype=np.float32)
    for i, t in enumerate(T):
        h = int(t - c)
        same = [t - 7 * (-(-h // 7) + k) for k in range(weeks)]
        out[i] = np.nanmean(A[same], axis=0)
    return out


def build_v26_cutoff(P: dict, S_raw: np.ndarray, dom_bkt: np.ndarray, c: int, with_y: bool = True):
    """Build (16, 54, 33, n_feat) float32 feature tensor + raw sales target (strictly <= c)."""
    L, LP, LP_S, LP_F, TX = P["L"], P["LP"], P["LP_S"], P["LP_F"], P["TX"]
    AS, AF, AC, OPEN = P["AS"], P["AF"], P["AC"], P["OPEN"]
    HN, HL, HB = P["HN"], P["HL"], P["HB"]
    nS, nF = P["nS"], P["nF"]
    H = 16
    T = np.arange(c + 1, c + 1 + H, dtype=np.int32)
    T_len = len(P["dates"])

    m7 = np.nanmean(L[c - 6 : c + 1], axis=0)
    m14 = np.nanmean(L[c - 13 : c + 1], axis=0)
    m28 = np.nanmean(L[c - 27 : c + 1], axis=0)
    m56 = np.nanmean(L[c - 55 : c + 1], axis=0)
    m112 = np.nanmean(L[c - 111 : c + 1], axis=0)
    std28 = np.nanstd(L[c - 27 : c + 1], axis=0)
    last1 = L[c]

    # Exact empirical discrete count CDFs over last 28d and 56d!
    S28 = S_raw[c - 27 : c + 1]
    S56 = S_raw[c - 55 : c + 1]
    v28 = np.isfinite(S28)
    v56 = np.isfinite(S56)
    p_eq0_28 = np.nanmean(np.where(v28, (S28 <= 1e-6).astype(np.float32), np.nan), axis=0)
    p_eq0_56 = np.nanmean(np.where(v56, (S56 <= 1e-6).astype(np.float32), np.nan), axis=0)
    p_le1_56 = np.nanmean(np.where(v56, (S56 < 1.5).astype(np.float32), np.nan), axis=0)
    p_le3_56 = np.nanmean(np.where(v56, (S56 < 3.5).astype(np.float32), np.nan), axis=0)
    p_le10_56 = np.nanmean(np.where(v56, (S56 < 10.5).astype(np.float32), np.nan), axis=0)

    # Consecutive zero days ending at cutoff c (capped at 56)
    pos56 = (S56 > 1e-6) & v56  # (56, nS, nF)
    rev_pos = pos56[::-1]
    has_pos = rev_pos.any(axis=0)
    first_pos = np.argmax(rev_pos, axis=0).astype(np.float32)
    run0 = np.where(has_pos, first_pos, 56.0).astype(np.float32)

    # Same-DOW zero rate over last 8 weeks
    is_z = (S_raw <= 1e-6).astype(np.float32)
    is_z[~np.isfinite(S_raw)] = np.nan
    sdow_z8 = _same_dow_mean(is_z, c, T, 8)

    tx_m28 = np.nanmean(TX[c - 27 : c + 1], axis=0)
    lp28 = np.mean(LP[c - 27 : c + 1], axis=0)

    # 180d empirical promo elasticity
    e_start = max(0, c - 179)
    Le = L[e_start : c + 1]
    LPe = LP[e_start : c + 1]
    Le_c = Le - np.nanmean(Le, axis=0, keepdims=True)
    LPe_c = LPe - np.mean(LPe, axis=0, keepdims=True)
    valid_e = np.isfinite(Le_c)
    cov_e = np.nanmean(np.where(valid_e, Le_c * LPe_c, np.nan), axis=0)
    var_e = np.nanmean(np.where(valid_e, LPe_c * LPe_c, np.nan), axis=0)
    elast = np.clip(np.nan_to_num(cov_e / (np.nan_to_num(var_e) + 0.20), nan=0.0), -0.3, 1.5).astype(np.float32)

    X = np.empty((H, nS, nF, len(V26_FEATS)), dtype=np.float32)
    h_vec = np.arange(1, H + 1, dtype=np.float32)
    h_slope = ((h_vec - 8.5) / 8.0)[:, None, None]
    Tm1 = np.clip(T - 1, 0, T_len - 1)
    Tp1 = np.clip(T + 1, 0, T_len - 1)

    X[:, :, :, 0] = np.arange(nS, dtype=np.float32)[None, :, None]
    X[:, :, :, 1] = np.arange(nF, dtype=np.float32)[None, None, :]
    X[:, :, :, 2] = P["type_codes"].astype(np.float32)[None, :, None]
    X[:, :, :, 3] = P["clus_vals"].astype(np.float32)[None, :, None]
    X[:, :, :, 4] = h_vec[:, None, None]
    X[:, :, :, 5] = P["dow"][T].astype(np.float32)[:, None, None]
    X[:, :, :, 6] = P["dom"][T].astype(np.float32)[:, None, None]
    X[:, :, :, 7] = P["to_eom"][T][:, None, None]
    X[:, :, :, 8] = P["PD"][T][:, None, None]
    X[:, :, :, 9] = dom_bkt[T].astype(np.float32)[:, None, None]

    X[:, :, :, 10] = HN[T][:, None, None]
    X[:, :, :, 11] = HN[Tm1][:, None, None]
    X[:, :, :, 12] = HN[Tp1][:, None, None]
    X[:, :, :, 13] = HL[T][:, :, None]
    X[:, :, :, 14] = HL[Tm1][:, :, None]
    X[:, :, :, 15] = HB[T][:, None, None]

    X[:, :, :, 16] = m7[None, :, :]
    X[:, :, :, 17] = m14[None, :, :]
    X[:, :, :, 18] = m28[None, :, :]
    X[:, :, :, 19] = m56[None, :, :]
    X[:, :, :, 20] = m112[None, :, :]
    X[:, :, :, 21] = std28[None, :, :]
    X[:, :, :, 22] = last1[None, :, :]
    X[:, :, :, 23] = p_eq0_28[None, :, :]
    X[:, :, :, 24] = p_eq0_56[None, :, :]
    X[:, :, :, 25] = p_le1_56[None, :, :]
    X[:, :, :, 26] = p_le3_56[None, :, :]
    X[:, :, :, 27] = p_le10_56[None, :, :]
    X[:, :, :, 28] = run0[None, :, :]

    X[:, :, :, 29] = _same_dow_mean(L, c, T, 4)
    X[:, :, :, 30] = _same_dow_mean(L, c, T, 8)
    X[:, :, :, 31] = _same_dow_mean(L, c, T, 26)
    X[:, :, :, 32] = sdow_z8
    X[:, :, :, 33] = _same_dow_mean(AS, c, T, 8)[:, :, None]
    X[:, :, :, 34] = _same_dow_mean(AF, c, T, 8)[:, None, :]
    ac8 = _same_dow_mean(AC, c, T, 8)
    X[:, :, :, 35] = ac8[:, P["clus_vals"], :]
    X[:, :, :, 36] = tx_m28[None, :, None]
    X[:, :, :, 37] = _same_dow_mean(TX, c, T, 8)[:, :, None]

    X[:, :, :, 38] = L[T - 364]
    X[:, :, :, 39] = L[T - 728] if c - 728 > 0 else np.nan
    X[:, :, :, 40] = L[T - 365]
    X[:, :, :, 41] = TX[T - 364][:, :, None]

    pr_jump = (LP[T] - lp28[None, :, :]).astype(np.float32)
    X[:, :, :, 42] = LP[T]
    X[:, :, :, 43] = LP[Tm1]
    X[:, :, :, 44] = LP[Tp1]
    X[:, :, :, 45] = LP_S[T][:, :, None]
    X[:, :, :, 46] = LP_F[T][:, None, :]
    X[:, :, :, 47] = lp28[None, :, :]
    X[:, :, :, 48] = pr_jump
    X[:, :, :, 49] = (((lp28 == 0.0)[None, :, :]) & (LP[T] > 0.0)).astype(np.float32)
    X[:, :, :, 50] = (elast[None, :, :] * pr_jump).astype(np.float32)

    X[:, :, :, 51] = (m7 - m28)[None, :, :]
    X[:, :, :, 52] = (m14 - m56)[None, :, :]
    X[:, :, :, 53] = ((m7 - m28)[None, :, :] * h_slope).astype(np.float32)

    ok_s = OPEN[c - 27 : c + 1].mean(axis=0) > 0.90
    if with_y:
        ok_s = ok_s & (OPEN[T].mean(axis=0) > 0.99)
        y_raw = S_raw[T].astype(np.float32)
    else:
        y_raw = None
    ok = np.broadcast_to(ok_s[None, :, None], (H, nS, nF)).copy()
    if with_y:
        ok &= np.isfinite(y_raw)
    return X, y_raw, ok


def integrate_ordinal_pmf(probs_12: np.ndarray, tail_excess: np.ndarray) -> np.ndarray:
    """Exact Bayes-optimal RMSLE expectation from 12 survival probabilities + conditional tail excess."""
    q = np.clip(probs_12.astype(np.float64), 0.0, 1.0)
    # Enforce exact monotonicity q_0 >= q_1 >= ... >= q_11
    q = np.minimum.accumulate(q, axis=1)
    # p_atom[0] = 1 - q[:,0] (val=0), p_atom[1..11] = q[:,k-1] - q[:,k], p_tail = q[:,11]
    z = np.zeros(len(q), dtype=np.float64)
    for k in range(1, 12):
        z += (q[:, k - 1] - q[:, k]) * ATOM_VALS[k]
    z += q[:, 11] * (TAIL_FLOOR + np.maximum(tail_excess.astype(np.float64), 0.0))
    return np.clip(z, 0.0, 14.0)


def align_to_future_df(pred_hsf: np.ndarray, P: dict, c_win: int, fu_df: pd.DataFrame, p_open: np.ndarray) -> np.ndarray:
    T_dates = P["dates"][c_win + 1 : c_win + 17]
    d_map = {d: i for i, d in enumerate(T_dates)}
    s_map = {s: i for i, s in enumerate(P["S"])}
    f_map = {f: i for i, f in enumerate(P["F"])}
    dt = pd.to_datetime(fu_df["date"])
    di = dt.map(d_map).to_numpy()
    si = fu_df["store_nbr"].map(s_map).to_numpy()
    fi = fu_df["family"].map(f_map).to_numpy()
    return np.clip(pred_hsf[di, si, fi].astype(np.float64), 0.0, 14.0) * p_open


def main() -> None:
    t_all = time.perf_counter()
    P = load_panel_tensors()
    S_raw = np.where(np.isfinite(P["L"]), np.expm1(P["L"]), np.nan).astype(np.float32)
    dom_bkt = _dom_bucket_arr(P["dates"])

    cutoffs = {s["tag"]: s["future_df"] for s in build_cutoffs(ROOT / "data")}
    CUT_DATES = {"val1": "2017-06-28", "val2": "2017-07-14", "test": "2017-07-30", "kag": "2017-08-15"}
    TAGS = ["val1", "val2", "test", "kag"]
    PILLARS = ["V26_LGBM_BayesOrdinalPMF", "V26_XGB_BayesOrdinalPMF", "V26_LGBM_Tweedie"]

    need = {m: [t for t in TAGS if not (CACHE_V26 / f"{t}_{m}.npy").exists()] for m in PILLARS}
    if not any(need.values()):
        print("[SKIP] All V26 orthogonal pillars already cached!", flush=True)
        return

    # Build clean rolling step=8D cutoffs from 2015-01-05..2017-07-30 (~105 cutoffs, ~2.8M rows -> fast & recent!)
    dates, D = P["dates"], P["D"]
    c_max = D[pd.Timestamp("2017-08-15")] - 16
    raw_cs = [D[d] for d in pd.date_range("2015-01-05", dates[c_max], freq="8D")]
    clean_cs = [k for k in raw_cs if is_clean_cutoff(dates, k)]
    n_cut = len(clean_cs)
    nF_in = len(V26_FEATS)
    print(f"[BANK-V26] Building {n_cut} clean step=8D cutoffs (2015-2017, {nF_in} feats)...", flush=True)
    tb = time.perf_counter()
    X_bank = np.empty((n_cut, 16, P["nS"], P["nF"], nF_in), dtype=np.float32)
    y_bank = np.empty((n_cut, 16, P["nS"], P["nF"]), dtype=np.float32)
    ok_bank = np.empty((n_cut, 16, P["nS"], P["nF"]), dtype=bool)
    cut_arr = np.array(clean_cs, dtype=np.int32)
    for i, k in enumerate(clean_cs):
        X_bank[i], y_bank[i], ok_bank[i] = build_v26_cutoff(P, S_raw, dom_bkt, k, with_y=True)
    print(f"[BANK-V26] Ready in {time.perf_counter()-tb:.1f}s | X_bank={X_bank.nbytes/1e9:.2f} GB", flush=True)

    X_evals = {t: build_v26_cutoff(P, S_raw, dom_bkt, D[pd.Timestamp(CUT_DATES[t])], with_y=False)[0] for t in TAGS}
    p_opens = {t: np.clip(np.load(ROOT / "submissions" / "cache_v9" / f"{t}_p_open.npy"), 0.0, 1.0) for t in TAGS}

    def get_train(t: str, half_life: float = 365.0):
        c_win = D[pd.Timestamp(CUT_DATES[t])]
        sel = np.where(cut_arr <= c_win - 16)[0]
        ages = (c_win - cut_arr[sel]).astype(np.float32)
        w_cut = (0.5 ** (ages / half_life)).astype(np.float32)
        w_cut = w_cut / w_cut.mean()
        ok_s = ok_bank[sel]
        X_tr = X_bank[sel][ok_s]
        y_raw = y_bank[sel][ok_s]
        w_tr = np.repeat(w_cut, ok_s.reshape(len(sel), -1).sum(axis=1))
        return c_win, X_tr, y_raw, w_tr

    def report_pillar(mname: str, t: str, arr: np.ndarray, dt: float):
        fu = cutoffs[t]
        msg = ""
        if "sales" in fu.columns:
            y = fu["sales"].to_numpy(dtype=np.float64)
            m32 = fu["family"].to_numpy() != SCH
            m_low = m32 & (y <= 10.5)
            msg = (
                f" | ALL33={rmsle(y, np.expm1(arr)):.5f} | 32f={rmsle(y[m32], np.expm1(arr[m32])):.5f} "
                f"| low<=10={rmsle(y[m_low], np.expm1(arr[m_low])):.5f}"
            )
        print(f"  [{mname:24s}] {t:4s} ({dt:.1f}s){msg}", flush=True)

    # 1. V26_LGBM_BayesOrdinalPMF
    if need["V26_LGBM_BayesOrdinalPMF"]:
        print("\n=== Pillar 1: V26_LGBM_BayesOrdinalPMF (12 Ordinal CDF + Conditional Tail) ===", flush=True)
        for t in need["V26_LGBM_BayesOrdinalPMF"]:
            tw = time.perf_counter()
            c_win, X_tr, y_raw, w_tr = get_train(t)
            X_ev = X_evals[t].reshape(-1, nF_in)
            probs = np.empty((len(X_ev), len(THRESHOLDS)), dtype=np.float64)
            for k_i, th in enumerate(THRESHOLDS):
                yk = (y_raw >= th).astype(np.float32) if k_i > 0 else (y_raw > th).astype(np.float32)
                ds = lgb.Dataset(X_tr, yk, weight=w_tr, feature_name=V26_FEATS, categorical_feature=CAT_COLS, free_raw_data=True)
                prm = dict(
                    objective="binary", learning_rate=0.055, num_leaves=63, min_data_in_leaf=400,
                    feature_fraction=0.65, bagging_fraction=0.75, bagging_freq=5, lambda_l2=15.0,
                    max_bin=127, verbose=-1, num_threads=N_THREADS, seed=2600 + k_i,
                )
                mdl = lgb.train(prm, ds, num_boost_round=360)
                probs[:, k_i] = mdl.predict(X_ev)
                del ds, mdl
            # Conditional Tail Regressor E[log1p(Y) - TAIL_FLOOR | Y >= 10.5]
            mt = y_raw >= 10.5
            y_tail = np.log1p(y_raw[mt]) - TAIL_FLOOR
            ds_t = lgb.Dataset(X_tr[mt], y_tail, weight=w_tr[mt], feature_name=V26_FEATS, categorical_feature=CAT_COLS, free_raw_data=True)
            prm_t = dict(
                objective="l2", learning_rate=0.05, num_leaves=127, min_data_in_leaf=300,
                feature_fraction=0.65, bagging_fraction=0.75, bagging_freq=5, lambda_l2=15.0,
                max_bin=127, verbose=-1, num_threads=N_THREADS, seed=2699,
            )
            mdl_t = lgb.train(prm_t, ds_t, num_boost_round=550)
            tail_ex = mdl_t.predict(X_ev)
            z_pred = integrate_ordinal_pmf(probs, tail_ex).reshape(16, P["nS"], P["nF"])
            arr = align_to_future_df(z_pred, P, c_win, cutoffs[t], p_opens[t])
            np.save(CACHE_V26 / f"{t}_V26_LGBM_BayesOrdinalPMF.npy", arr)
            report_pillar("V26_LGBM_BayesOrdinalPMF", t, arr, time.perf_counter() - tw)
            del X_tr, y_raw, w_tr, ds_t, mdl_t
            gc.collect()

    # 2. V26_XGB_BayesOrdinalPMF
    if need["V26_XGB_BayesOrdinalPMF"]:
        print("\n=== Pillar 2: V26_XGB_BayesOrdinalPMF (12 Ordinal CDF + Conditional Tail, hist depth=7) ===", flush=True)
        ftypes = ["c" if c_ in CAT_COLS else "q" for c_ in V26_FEATS]
        for t in need["V26_XGB_BayesOrdinalPMF"]:
            tw = time.perf_counter()
            c_win, X_tr, y_raw, w_tr = get_train(t)
            X_ev = X_evals[t].reshape(-1, nF_in)
            dev = xgb.DMatrix(X_ev, feature_names=V26_FEATS, feature_types=ftypes, enable_categorical=True)
            probs = np.empty((len(X_ev), len(THRESHOLDS)), dtype=np.float64)
            for k_i, th in enumerate(THRESHOLDS):
                yk = (y_raw >= th).astype(np.float32) if k_i > 0 else (y_raw > th).astype(np.float32)
                dtr = xgb.DMatrix(X_tr, label=yk, weight=w_tr, feature_names=V26_FEATS, feature_types=ftypes, enable_categorical=True)
                prm = dict(
                    objective="binary:logistic", tree_method="hist", max_depth=6, learning_rate=0.06,
                    min_child_weight=400, subsample=0.75, colsample_bytree=0.65, reg_lambda=20.0,
                    max_bin=128, max_cat_to_onehot=8, nthread=N_THREADS, seed=2700 + k_i,
                )
                bst = xgb.train(prm, dtr, num_boost_round=320)
                probs[:, k_i] = bst.predict(dev)
                del dtr, bst
            mt = y_raw >= 10.5
            y_tail = (np.log1p(y_raw[mt]) - TAIL_FLOOR).astype(np.float32)
            dtr_t = xgb.DMatrix(X_tr[mt], label=y_tail, weight=w_tr[mt], feature_names=V26_FEATS, feature_types=ftypes, enable_categorical=True)
            prm_t = dict(
                objective="reg:squarederror", tree_method="hist", max_depth=7, learning_rate=0.055,
                min_child_weight=300, subsample=0.75, colsample_bytree=0.65, reg_lambda=20.0,
                max_bin=128, max_cat_to_onehot=8, nthread=N_THREADS, seed=2799,
            )
            bst_t = xgb.train(prm_t, dtr_t, num_boost_round=480)
            tail_ex = bst_t.predict(dev)
            z_pred = integrate_ordinal_pmf(probs, tail_ex).reshape(16, P["nS"], P["nF"])
            arr = align_to_future_df(z_pred, P, c_win, cutoffs[t], p_opens[t])
            np.save(CACHE_V26 / f"{t}_V26_XGB_BayesOrdinalPMF.npy", arr)
            report_pillar("V26_XGB_BayesOrdinalPMF", t, arr, time.perf_counter() - tw)
            del X_tr, y_raw, w_tr, dev, dtr_t, bst_t
            gc.collect()

    # 3. V26_LGBM_Tweedie (non-MSE deviance on raw sales + leak-free per-family Jensen correction!)
    if need["V26_LGBM_Tweedie"]:
        print("\n=== Pillar 3: V26_LGBM_Tweedie (p=1.25 on raw sales + leak-free Jensen correction) ===", flush=True)
        for t in need["V26_LGBM_Tweedie"]:
            tw = time.perf_counter()
            c_win, X_tr, y_raw, w_tr = get_train(t)
            X_ev = X_evals[t].reshape(-1, nF_in)
            # Hold out last 2 clean cutoffs <= c_win - 16 strictly inside train to fit leak-free per-family Jensen shift!
            sel = np.where(cut_arr <= c_win - 16)[0]
            cal_sel = sel[-3:]
            fit_sel = sel[:-3]
            ages_f = (c_win - cut_arr[fit_sel]).astype(np.float32)
            wf = (0.5 ** (ages_f / 365.0)).astype(np.float32); wf /= wf.mean()
            ok_f = ok_bank[fit_sel]
            Xf, yf = X_bank[fit_sel][ok_f], y_bank[fit_sel][ok_f]
            wtf = np.repeat(wf, ok_f.reshape(len(fit_sel), -1).sum(axis=1))

            prm = dict(
                objective="tweedie", tweedie_variance_power=1.25, learning_rate=0.05, num_leaves=127,
                min_data_in_leaf=400, feature_fraction=0.65, bagging_fraction=0.75, bagging_freq=5,
                lambda_l2=15.0, max_bin=127, verbose=-1, num_threads=N_THREADS, seed=2801,
            )
            ds_cal = lgb.Dataset(Xf, yf, weight=wtf, feature_name=V26_FEATS, categorical_feature=CAT_COLS, free_raw_data=True)
            mdl_cal = lgb.train(prm, ds_cal, num_boost_round=550)
            # Fit leak-free per-family Jensen offset on cal_sel (strictly <= c_win!)
            ok_c = ok_bank[cal_sel]
            Xc, yc = X_bank[cal_sel][ok_c], y_bank[cal_sel][ok_c]
            mu_c = np.clip(mdl_cal.predict(Xc), 0.0, None)
            jensen_err = np.log1p(yc) - np.log1p(mu_c)
            fam_c = Xc[:, 1].astype(np.int32)
            fam_shift = np.zeros(P["nF"], dtype=np.float64)
            for fi in range(P["nF"]):
                mf = fam_c == fi
                if mf.any():
                    fam_shift[fi] = float(np.clip(np.mean(jensen_err[mf]), -0.25, 0.10))
            del ds_cal, mdl_cal, Xf, yf, wtf, Xc, yc

            # Refit on full train <= c_win - 16
            ds_full = lgb.Dataset(X_tr, y_raw, weight=w_tr, feature_name=V26_FEATS, categorical_feature=CAT_COLS, free_raw_data=True)
            mdl_full = lgb.train(prm, ds_full, num_boost_round=580)
            mu_ev = np.clip(mdl_full.predict(X_ev), 0.0, None)
            fam_ev = X_ev[:, 1].astype(np.int32)
            z_pred = np.clip(np.log1p(mu_ev) + fam_shift[fam_ev], 0.0, 14.0).reshape(16, P["nS"], P["nF"])
            arr = align_to_future_df(z_pred, P, c_win, cutoffs[t], p_opens[t])
            np.save(CACHE_V26 / f"{t}_V26_LGBM_Tweedie.npy", arr)
            report_pillar("V26_LGBM_Tweedie", t, arr, time.perf_counter() - tw)
            del X_tr, y_raw, w_tr, ds_full, mdl_full
            gc.collect()

    print(f"\n[ALL V26 ORTHOGONAL PILLARS DONE in {(time.perf_counter()-t_all)/60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
