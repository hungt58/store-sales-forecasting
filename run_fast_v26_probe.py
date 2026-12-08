"""Fast V26 Orthogonal Base Pillar Probe (~5 minutes total on 16 threads!).

Trains 2 genuinely orthogonal non-MSE base pillars on `val1, val2, test, kag` (`step=12D`, 2015-2017):
  1. `V26_LGBM_BayesOrdinalPMF`: 12 monotonic survival classifiers + conditional tail -> exact Bayes E[log1p(Y)]
  2. `V26_LGBM_Tweedie`        : Tweedie p=1.25 on raw sales + leak-free per-family Jensen correction

Immediately audits BOTH pillars strictly OOS across `val1, val2, test` on top of our NEW `v23m + Shape-V8` champion
(separating full blend, low-count sparse-routed blend, and zero-mean within-series shape-only blend!).
"""
from __future__ import annotations

import gc
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "shape_v7"))
sys.path.insert(0, str(ROOT / "shape_v8"))

from src.metrics import rmsle  # noqa: E402
from train_v9 import build_cutoffs  # noqa: E402
from train_shape_v7_models import is_clean_cutoff, load_panel_tensors  # noqa: E402
from train_shape_v8_models import _dom_bucket_arr  # noqa: E402
from train_v26_orthogonal_pillars import (  # noqa: E402
    CAT_COLS,
    TAIL_FLOOR,
    THRESHOLDS,
    V26_FEATS,
    align_to_future_df,
    build_v26_cutoff,
    integrate_ordinal_pmf,
)

N_THREADS = min(16, os.cpu_count() or 8)
CACHE_V26 = ROOT / "submissions" / "cache_v26"
CACHE_V26.mkdir(parents=True, exist_ok=True)
SCH = "SCHOOL AND OFFICE SUPPLIES"


def cen(arr: np.ndarray, fu: pd.DataFrame) -> np.ndarray:
    key = [fu["store_nbr"].to_numpy(), fu["family"].to_numpy()]
    return arr - pd.Series(arr).groupby(key).transform("mean").to_numpy(dtype=np.float64)


def main() -> None:
    t_all = time.perf_counter()
    P = load_panel_tensors()
    S_raw = np.where(np.isfinite(P["L"]), np.expm1(P["L"]), np.nan).astype(np.float32)
    dom_bkt = _dom_bucket_arr(P["dates"])

    cutoffs = {s["tag"]: s for s in build_cutoffs(ROOT / "data")}
    CUT_DATES = {"val1": "2017-06-28", "val2": "2017-07-14", "test": "2017-07-30", "kag": "2017-08-15"}
    TAGS = ["val1", "val2", "test", "kag"]
    PILLARS = ["V26_LGBM_BayesOrdinalPMF", "V26_LGBM_Tweedie"]

    need = {m: [t for t in TAGS if not (CACHE_V26 / f"{t}_{m}.npy").exists()] for m in PILLARS}
    if any(need.values()):
        dates, D = P["dates"], P["D"]
        c_max = D[pd.Timestamp("2017-08-15")] - 16
        # step=12D coprime to 7 (gcd(12,7)=1) -> ~72 clean cutoffs (~1.9M rows -> ultra fast!)
        raw_cs = [D[d] for d in pd.date_range("2015-01-05", dates[c_max], freq="12D")]
        clean_cs = [k for k in raw_cs if is_clean_cutoff(dates, k)]
        n_cut, nF_in = len(clean_cs), len(V26_FEATS)
        tb = time.perf_counter()
        X_bank = np.empty((n_cut, 16, P["nS"], P["nF"], nF_in), dtype=np.float32)
        y_bank = np.empty((n_cut, 16, P["nS"], P["nF"]), dtype=np.float32)
        ok_bank = np.empty((n_cut, 16, P["nS"], P["nF"]), dtype=bool)
        cut_arr = np.array(clean_cs, dtype=np.int32)
        for i, k in enumerate(clean_cs):
            X_bank[i], y_bank[i], ok_bank[i] = build_v26_cutoff(P, S_raw, dom_bkt, k, with_y=True)
        print(f"[BANK-V26-FAST] {n_cut} step=12D cutoffs ready in {time.perf_counter()-tb:.1f}s ({X_bank.nbytes/1e9:.2f} GB)", flush=True)

        X_evals = {t: build_v26_cutoff(P, S_raw, dom_bkt, D[pd.Timestamp(CUT_DATES[t])], with_y=False)[0] for t in TAGS}
        p_opens = {t: np.clip(np.load(ROOT / "submissions" / "cache_v9" / f"{t}_p_open.npy"), 0.0, 1.0) for t in TAGS}

        def get_train(t: str):
            c_win = D[pd.Timestamp(CUT_DATES[t])]
            sel = np.where(cut_arr <= c_win - 16)[0]
            ages = (c_win - cut_arr[sel]).astype(np.float32)
            w_cut = (0.5 ** (ages / 365.0)).astype(np.float32); w_cut /= w_cut.mean()
            ok_s = ok_bank[sel]
            X_tr = X_bank[sel][ok_s]
            y_raw = y_bank[sel][ok_s]
            w_tr = np.repeat(w_cut, ok_s.reshape(len(sel), -1).sum(axis=1))
            return c_win, sel, X_tr, y_raw, w_tr

        # 1. V26_LGBM_BayesOrdinalPMF
        if need["V26_LGBM_BayesOrdinalPMF"]:
            print("\n=== Fast V26 Pillar 1: V26_LGBM_BayesOrdinalPMF ===", flush=True)
            for t in need["V26_LGBM_BayesOrdinalPMF"]:
                tw = time.perf_counter()
                c_win, _, X_tr, y_raw, w_tr = get_train(t)
                X_ev = X_evals[t].reshape(-1, nF_in)
                probs = np.empty((len(X_ev), len(THRESHOLDS)), dtype=np.float64)
                for k_i, th in enumerate(THRESHOLDS):
                    yk = (y_raw >= th).astype(np.float32) if k_i > 0 else (y_raw > th).astype(np.float32)
                    ds = lgb.Dataset(X_tr, yk, weight=w_tr, feature_name=V26_FEATS, categorical_feature=CAT_COLS, free_raw_data=True)
                    prm = dict(
                        objective="binary", learning_rate=0.065, num_leaves=63, min_data_in_leaf=400,
                        feature_fraction=0.65, bagging_fraction=0.75, bagging_freq=5, lambda_l2=15.0,
                        max_bin=127, verbose=-1, num_threads=N_THREADS, seed=2600 + k_i,
                    )
                    mdl = lgb.train(prm, ds, num_boost_round=280)
                    probs[:, k_i] = mdl.predict(X_ev)
                    del ds, mdl
                mt = y_raw >= 10.5
                ds_t = lgb.Dataset(X_tr[mt], np.log1p(y_raw[mt]) - TAIL_FLOOR, weight=w_tr[mt], feature_name=V26_FEATS, categorical_feature=CAT_COLS, free_raw_data=True)
                prm_t = dict(
                    objective="l2", learning_rate=0.06, num_leaves=127, min_data_in_leaf=300,
                    feature_fraction=0.65, bagging_fraction=0.75, bagging_freq=5, lambda_l2=15.0,
                    max_bin=127, verbose=-1, num_threads=N_THREADS, seed=2699,
                )
                mdl_t = lgb.train(prm_t, ds_t, num_boost_round=420)
                tail_ex = mdl_t.predict(X_ev)
                z_pred = integrate_ordinal_pmf(probs, tail_ex).reshape(16, P["nS"], P["nF"])
                arr = align_to_future_df(z_pred, P, c_win, cutoffs[t]["future_df"], p_opens[t])
                np.save(CACHE_V26 / f"{t}_V26_LGBM_BayesOrdinalPMF.npy", arr)
                fu = cutoffs[t]["future_df"]
                msg = ""
                if "sales" in fu.columns:
                    y = fu["sales"].to_numpy(dtype=np.float64); m32 = fu["family"].to_numpy() != SCH; ml = m32 & (y <= 10.5)
                    msg = f" | ALL33={rmsle(y, np.expm1(arr)):.5f} | 32f={rmsle(y[m32], np.expm1(arr[m32])):.5f} | low<=10={rmsle(y[ml], np.expm1(arr[ml])):.5f}"
                print(f"  [V26_OrdinalPMF] {t:4s} ({time.perf_counter()-tw:.1f}s){msg}", flush=True)
                del X_tr, y_raw, w_tr, ds_t, mdl_t
                gc.collect()

        # 2. V26_LGBM_Tweedie
        if need["V26_LGBM_Tweedie"]:
            print("\n=== Fast V26 Pillar 2: V26_LGBM_Tweedie (p=1.25 + leak-free Jensen) ===", flush=True)
            for t in need["V26_LGBM_Tweedie"]:
                tw = time.perf_counter()
                c_win, sel, X_tr, y_raw, w_tr = get_train(t)
                X_ev = X_evals[t].reshape(-1, nF_in)
                cal_sel, fit_sel = sel[-2:], sel[:-2]
                ages_f = (c_win - cut_arr[fit_sel]).astype(np.float32)
                wf = (0.5 ** (ages_f / 365.0)).astype(np.float32); wf /= wf.mean()
                ok_f = ok_bank[fit_sel]
                Xf, yf = X_bank[fit_sel][ok_f], y_bank[fit_sel][ok_f]
                wtf = np.repeat(wf, ok_f.reshape(len(fit_sel), -1).sum(axis=1))
                prm = dict(
                    objective="tweedie", tweedie_variance_power=1.25, learning_rate=0.06, num_leaves=127,
                    min_data_in_leaf=400, feature_fraction=0.65, bagging_fraction=0.75, bagging_freq=5,
                    lambda_l2=15.0, max_bin=127, verbose=-1, num_threads=N_THREADS, seed=2801,
                )
                mdl_cal = lgb.train(prm, lgb.Dataset(Xf, yf, weight=wtf, feature_name=V26_FEATS, categorical_feature=CAT_COLS, free_raw_data=True), num_boost_round=420)
                ok_c = ok_bank[cal_sel]
                Xc, yc = X_bank[cal_sel][ok_c], y_bank[cal_sel][ok_c]
                jensen_err = np.log1p(yc) - np.log1p(np.clip(mdl_cal.predict(Xc), 0.0, None))
                fam_c = Xc[:, 1].astype(np.int32)
                fam_shift = np.array([float(np.clip(np.mean(jensen_err[fam_c == fi]), -0.25, 0.10)) if (fam_c == fi).any() else 0.0 for fi in range(P["nF"])])
                del mdl_cal, Xf, yf, wtf, Xc, yc
                mdl_full = lgb.train(prm, lgb.Dataset(X_tr, y_raw, weight=w_tr, feature_name=V26_FEATS, categorical_feature=CAT_COLS, free_raw_data=True), num_boost_round=450)
                mu_ev = np.clip(mdl_full.predict(X_ev), 0.0, None)
                z_pred = np.clip(np.log1p(mu_ev) + fam_shift[X_ev[:, 1].astype(np.int32)], 0.0, 14.0).reshape(16, P["nS"], P["nF"])
                arr = align_to_future_df(z_pred, P, c_win, cutoffs[t]["future_df"], p_opens[t])
                np.save(CACHE_V26 / f"{t}_V26_LGBM_Tweedie.npy", arr)
                fu = cutoffs[t]["future_df"]
                msg = ""
                if "sales" in fu.columns:
                    y = fu["sales"].to_numpy(dtype=np.float64); m32 = fu["family"].to_numpy() != SCH; ml = m32 & (y <= 10.5)
                    msg = f" | ALL33={rmsle(y, np.expm1(arr)):.5f} | 32f={rmsle(y[m32], np.expm1(arr[m32])):.5f} | low<=10={rmsle(y[ml], np.expm1(arr[ml])):.5f}"
                print(f"  [V26_Tweedie   ] {t:4s} ({time.perf_counter()-tw:.1f}s){msg}", flush=True)
                del X_tr, y_raw, w_tr, mdl_full
                gc.collect()

    # =========================================================================
    # STRICT OOS AUDIT ON TOP OF NEW `v23m + Shape-V8` CHAMPION (VAL1/VAL2/TEST)!
    # =========================================================================
    print("\n================ STRICT OOS AUDIT OF V26 ON TOP OF (v23m + Shape-V8) ================", flush=True)
    fr = pickle.load(open(ROOT / "shape_v7" / "ml_tang2_v6b" / "pp" / "ml" / "frames_ml.pkl", "rb"))["frames"]
    v8_packs = {m: pickle.load(open(ROOT / "shape_v8" / "out" / f"l2_pack_{m}.pkl", "rb")) for m in ("V8f_LGBM", "V8f_XGB", "V8f_NN")}
    v7_cb = pickle.load(open(ROOT / "shape_v7" / "out" / "l2_pack_V7_CatB.pkl", "rb"))
    v6_p = pickle.load(open(ROOT / "shape_v7" / "out" / "l2_pack_V6_repro.pkl", "rb"))
    v3_p = pickle.load(open(ROOT / "shape_v7" / "out" / "l2_pack_V3c_repro.pkl", "rb"))

    base_v8, v26_aligned, y_log, fu_al, low_r = {}, {}, {}, {}, {}
    for t in ("val1", "val2", "test"):
        f = fr[t][0].reset_index(drop=True)
        fu = cutoffs[t]["future_df"].copy(); fu["date"] = pd.to_datetime(fu["date"])
        tr_df = cutoffs[t]["train_df"]
        sub = tr_df[tr_df["date"] >= "2017-01-01"]
        lrmap = sub.groupby("family")["sales"].apply(lambda s: float((s <= 15.0).mean()))
        low_r[t] = f["family"].map(lrmap).to_numpy(dtype=np.float64)

        v23m = np.maximum(np.load(ROOT / "shape_v7" / "v23m_aligned" / f"v23m_{t}.npy"), 0.0)
        pb = np.maximum(f["pb"].to_numpy(), 0.0)
        sch = (f["family"] == SCH).to_numpy()
        adj_v23 = (0.35 * v8_packs["V8f_LGBM"]["v23"][t] + 0.20 * v8_packs["V8f_XGB"]["v23"][t] +
                   0.15 * v8_packs["V8f_NN"]["v23"][t] + 0.15 * v7_cb["v23"][t] + 0.08 * v6_p["v23"][t] + 0.07 * v3_p["v23"][t])
        adj_pb  = (0.35 * v8_packs["V8f_LGBM"]["pb"][t]  + 0.20 * v8_packs["V8f_XGB"]["pb"][t]  +
                   0.15 * v8_packs["V8f_NN"]["pb"][t]  + 0.15 * v7_cb["pb"][t]  + 0.08 * v6_p["pb"][t]  + 0.07 * v3_p["pb"][t])
        w_v23 = np.maximum(v23m + 0.70 * np.where(sch, 0.0, adj_v23), 0.0)
        w_pb  = np.maximum(pb + 0.70 * adj_pb, 0.0)
        base_v8[t] = np.where(sch, 0.50 * v23m + 0.50 * w_pb, 0.85 * w_v23 + 0.15 * w_pb)
        y_log[t] = f["ly"].to_numpy()
        fu_al[t] = f

        v26_aligned[t] = {}
        for m in PILLARS:
            raw = np.load(CACHE_V26 / f"{t}_{m}.npy")
            src = fu[["date", "store_nbr", "family"]].assign(v=raw)
            v26_aligned[t][m] = f[["date", "store_nbr", "family"]].merge(src, on=["date", "store_nbr", "family"], how="left")["v"].to_numpy(dtype=np.float64)

    b_scores = {t: float(np.sqrt(np.mean((y_log[t] - base_v8[t]) ** 2))) for t in ("val1", "val2", "test")}
    print(f"  [BASE v23m+ShapeV8] V1={b_scores['val1']:.5f} | V2={b_scores['val2']:.5f} | TE={b_scores['test']:.5f} | Mean={np.mean(list(b_scores.values())):.5f}", flush=True)

    for m in PILLARS + ["AVG_50_50"]:
        for mode in ("full_32f", "sparse_lr", "shape_only_32f"):
            for w in (0.04, 0.08, 0.12):
                ds, biases = [], []
                for t in ("val1", "val2", "test"):
                    f = fu_al[t]; sch = (f["family"] == SCH).to_numpy(); ch = base_v8[t]
                    p = 0.5 * (v26_aligned[t]["V26_LGBM_BayesOrdinalPMF"] + v26_aligned[t]["V26_LGBM_Tweedie"]) if m == "AVG_50_50" else v26_aligned[t][m]
                    if mode == "full_32f":
                        pred = np.where(~sch, (1 - w) * ch + w * p, ch)
                    elif mode == "sparse_lr":
                        wt = w * low_r[t]
                        pred = np.where(~sch, (1 - wt) * ch + wt * p, ch)
                    else:
                        d_sh = cen(p, f) - cen(ch, f)
                        pred = np.where(~sch, np.maximum(ch + w * d_sh, 0.0), ch)
                    ds.append(float(np.sqrt(np.mean((y_log[t] - pred) ** 2))) - b_scores[t])
                    biases.append(float(np.mean(pred[~sch] - ch[~sch])))
                if all(x < 0 for x in ds) or np.mean(ds) < -0.00003:
                    print(f"  {m:24s} {mode:14s} w={w:.2f} | V1:{ds[0]:+.5f} V2:{ds[1]:+.5f} TE:{ds[2]:+.5f} | Mean:{np.mean(ds):+.5f} | bias_mean={np.mean(biases):+.5f}", flush=True)

    print(f"\n[FAST V26 PROBE DONE in {(time.perf_counter()-t_all)/60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
