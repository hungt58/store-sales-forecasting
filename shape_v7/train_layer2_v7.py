"""Layer-2 Multi-Architecture Within-Series Shape Stack (`Shape-V7`).

Strictly compares on 7-window LOWO CV + untouched `test` holdout + direct `v23m` OOS (val1/val2/test):
  - Baseline `V3c` (no standalone shape features)
  - Baseline `V6_repro` (exact `s2_orig` features, matching V6b = 0.36584)
  - `V7-LGBM`    : Top-5 Optuna configs x 2 seeds with Shape-V7 Trio (LGBM + XGB + ShapeNet-2D) + rich V7 context
  - `V7-XGB`     : Regularized depth-wise hist XGBoost x 2 seeds on Shape-V7 features
  - `V7-CatBoost`: Regularized oblivious-tree CatBoost x 2 seeds on Shape-V7 features
  - `V7-Ensemble`: Clean CV-verified blend of the Layer-2 learners

Exports `kag` adjustment arrays (both `oldfeat` on v18 `0.36634` base and `v23mfeat` on `v23m` base)
into `shape_v7/out/` for final submission building.
"""
from __future__ import annotations

import gc
import json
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
import xgboost as xgb
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent.parent
V6_DIR = ROOT / "shape_v7" / "ml_tang2_v6b"
OUT_DIR = ROOT / "shape_v7" / "out"
V23M_DIR = ROOT / "shape_v7" / "v23m_aligned"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_THREADS = min(16, os.cpu_count() or 8)
SCH = "SCHOOL AND OFFICE SUPPLIES"
LABELED = ["p16a", "p16c", "p16b", "p17h2", "p17h1", "val1", "val2", "test"]
INNER = [w for w in LABELED if w != "test"]
HOLDOUT = "test"
KAG_STYLE = ["p16b", "p16c", "p17h1", "p17h2"]
CAT_COLS = ["fam", "store", "city", "stype", "cluster"]

# Import panel helpers from train_shape_v7_models for extra V7 centered context features
sys.path.insert(0, str(ROOT / "shape_v7"))
from train_shape_v7_models import CHK, build_cutoff_arrays, load_panel_tensors  # noqa: E402


def rmsle(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def series_center(arr: np.ndarray, keys: np.ndarray) -> np.ndarray:
    return arr - pd.Series(arr).groupby(keys).transform("mean").to_numpy(dtype=np.float64)


def make_win_keys(f: pd.DataFrame, w: str) -> np.ndarray:
    return (f"{w}|" + f["family"].astype(str) + "|" + f["store_nbr"].astype(str)).to_numpy()


def extract_v7_extra_context(P: dict, fr: dict) -> dict[str, pd.DataFrame]:
    """Build strictly leak-free V7 centered context columns aligned to frames_ml for each window."""
    # Map feature indices from train_shape_v7_models.FEAT_NAMES:
    # 11: hn_m1_c, 12: hn_p1_c, 14: hl_m1_c, 15: hl_p1_c, 16: hb_c
    # 22: p8_med, 23: ps8, 25: pf8, 27: pc8, 28: tx_p8, 33: ly_dom_c
    # 35: pr_m1_c, 36: pr_p1_c, 37: pr_store_c, 38: pr_fam_c, 40: pr_anom, 9: dsp
    col_map = {
        "v7_dsp": 9, "v7_hn_m1_c": 11, "v7_hn_p1_c": 12, "v7_hl_m1_c": 14, "v7_hl_p1_c": 15, "v7_hb_c": 16,
        "v7_p8_med": 22, "v7_ps8": 23, "v7_pf8": 25, "v7_pc8": 27, "v7_tx_p8": 28, "v7_ly_dom_c": 33,
        "v7_pr_m1_c": 35, "v7_pr_p1_c": 36, "v7_pr_store_c": 37, "v7_pr_fam_c": 38, "v7_pr_anom": 40,
    }
    s_map = {s: i for i, s in enumerate(P["S"])}
    f_map = {f: i for i, f in enumerate(P["F"])}
    out = {}
    for w in LABELED + ["kag"]:
        c_win = P["D"][pd.Timestamp(CHK[w])]
        Xg, _, _ = build_cutoff_arrays(P, c_win, with_y=False)
        f = fr[w][0].reset_index(drop=True)
        T_dates = P["dates"][c_win + 1 : c_win + 17]
        d_map = {d: i for i, d in enumerate(T_dates)}
        di = f["date"].map(d_map).to_numpy()
        si = f["store_nbr"].map(s_map).to_numpy()
        fi = f["family"].map(f_map).to_numpy()
        df_ext = pd.DataFrame(index=f.index)
        for name, idx in col_map.items():
            df_ext[name] = Xg[di, si, fi, idx].astype(np.float32)
        out[w] = df_ext
    return out


class FeatureEngine:
    def __init__(self, fr: dict, B: list[str], extra_ctx: dict[str, pd.DataFrame]):
        self.fr = fr
        self.B = B
        self.extra_ctx = extra_ctx
        k = fr["kag"][0]
        self.FAM = {v: i for i, v in enumerate(sorted(k["family"].unique()))}
        self.CITY = {v: i for i, v in enumerate(sorted(k["city"].unique()))}
        self.TYPE = {v: i for i, v in enumerate(sorted(k["type"].unique()))}

        data_dir = ROOT / "data"
        self.TR = pd.read_csv(data_dir / "train.csv", parse_dates=["date"], usecols=["date", "store_nbr", "family", "sales"])
        self.TR["l"] = np.log1p(self.TR["sales"])
        self.TR["dow"] = self.TR["date"].dt.dayofweek
        self.TX = pd.read_csv(data_dir / "transactions.csv", parse_dates=["date"])
        self.TX["lt"] = np.log1p(self.TX["transactions"])
        self.TX["dow"] = self.TX["date"].dt.dayofweek
        self._hs_cache: dict[str, pd.DataFrame] = {}

        # Load all standalone shape predictions
        self.shapes = {}
        for m in ("s2orig", "v7_lgb", "v7_xgb", "v7_nn"):
            self.shapes[m] = {w: np.load(OUT_DIR / f"shape_{m}_{w}.npy") for w in LABELED + ["kag"]}

    def _hist_shape(self, w: str, f: pd.DataFrame) -> pd.DataFrame:
        if w in self._hs_cache:
            return self._hs_cache[w]
        c = f["date"].min() - pd.Timedelta(days=1)
        g = self.TR[(self.TR["date"] > c - pd.Timedelta(days=56)) & (self.TR["date"] <= c)]
        out = pd.DataFrame(index=f.index)
        dow = f["date"].dt.dayofweek.to_numpy()
        s8 = g.groupby(["store_nbr", "family", "dow"])["l"].mean() - g.groupby(["store_nbr", "family"])["l"].mean()
        out["dow8_ser"] = pd.Series(list(zip(f["store_nbr"], f["family"], dow))).map(s8).fillna(0).to_numpy(dtype=np.float32)
        fm = g.groupby(["family", "dow"])["l"].mean() - g.groupby("family")["l"].mean()
        out["dow8_fam"] = pd.Series(list(zip(f["family"], dow))).map(fm).fillna(0).to_numpy(dtype=np.float32)
        t = self.TX[(self.TX["date"] > c - pd.Timedelta(days=56)) & (self.TX["date"] <= c)]
        tm = t.groupby(["store_nbr", "dow"])["lt"].mean() - t.groupby("store_nbr")["lt"].mean()
        out["dow8_txn"] = pd.Series(list(zip(f["store_nbr"], dow))).map(tm).fillna(0).to_numpy(dtype=np.float32)
        l2 = self.TR[["date", "store_nbr", "family", "l"]].copy()
        l2["date"] = l2["date"] + pd.Timedelta(days=728)
        v = f[["date", "store_nbr", "family"]].merge(l2, on=["date", "store_nbr", "family"], how="left")["l"].fillna(0).to_numpy()
        out["ly728_c"] = (v - pd.Series(v).groupby([f["store_nbr"].to_numpy(), f["family"].to_numpy()]).transform("mean").to_numpy()).astype(np.float32)
        self._hs_cache[w] = out
        return out

    def build_X(self, w: str, mode: str, pb_override: np.ndarray | None = None) -> pd.DataFrame:
        """mode in {'v3', 'v6', 'v7'}."""
        f, M = self.fr[w]
        f = f.reset_index(drop=True)
        pb = np.maximum(pb_override if pb_override is not None else f["pb"].to_numpy(), 0.0)
        key = [f["store_nbr"].to_numpy(), f["family"].to_numpy()]
        cen = lambda v: v - pd.Series(v).groupby(key).transform("mean").to_numpy()

        X = pd.DataFrame(index=f.index)
        X["fam"] = f["family"].map(self.FAM).to_numpy(dtype=np.int32)
        X["store"] = f["store_nbr"].to_numpy(dtype=np.int32)
        X["city"] = f["city"].map(self.CITY).to_numpy(dtype=np.int32)
        X["stype"] = f["type"].map(self.TYPE).to_numpy(dtype=np.int32)
        X["cluster"] = f["cluster"].to_numpy(dtype=np.int32)
        X["h"] = f["h"].to_numpy(dtype=np.float32)
        X["dow"] = f["dow"].to_numpy(dtype=np.float32)
        X["dom"] = f["dom"].to_numpy(dtype=np.float32)
        X["hol_nat"] = f["hol_nat"].to_numpy(dtype=np.float32)
        X["hol_loc"] = f["hol_loc"].to_numpy(dtype=np.float32)
        X["pb"] = pb.astype(np.float32)
        for c in ("m7", "m14", "m28", "m56", "sdow_mean", "last1", "ly364"):
            X[f"pb_{c}"] = (pb - f[c].to_numpy()).astype(np.float32)
        X["m7_m28"] = (f["m7"].to_numpy() - f["m28"].to_numpy()).astype(np.float32)
        X["m28_m56"] = (f["m28"].to_numpy() - f["m56"].to_numpy()).astype(np.float32)
        X["zero56"] = f["zero56"].to_numpy(dtype=np.float32)
        X["txn28"] = f["txn28"].to_numpy(dtype=np.float32)
        X["promo"] = np.log1p(f["onpromotion"].to_numpy()).astype(np.float32)
        X["promo28"] = np.log1p(f["promo28"].to_numpy()).astype(np.float32)
        X["dpromo"] = X["promo"] - X["promo28"]
        sp = f.groupby(["store_nbr", "family"])["onpromotion"].transform("mean")
        X["dpromo_ser"] = np.log1p(sp.to_numpy()).astype(np.float32) - X["promo28"]
        X["gd28"] = f["gd28"].to_numpy(dtype=np.float32)
        X["disp"] = f["disp"].to_numpy(dtype=np.float32)
        X["neu_gbd"] = (f["neu"].to_numpy() - f["gbd"].to_numpy()).astype(np.float32)
        for i in range(len(self.B)):
            X[f"d_{i}"] = (M[i] - pb).astype(np.float32)

        # V2 within-series centered features
        pb_c = cen(pb)
        X["pb_c"] = pb_c.astype(np.float32)
        X["sdow_c"] = (f["sdow_mean"].to_numpy() - f["m28"].to_numpy()).astype(np.float32)
        X["shape_gap"] = (pb_c - cen(np.nan_to_num(X["sdow_c"].to_numpy()))).astype(np.float32)
        X["ly364_c"] = cen(np.nan_to_num(f["ly364"].to_numpy(), nan=0.0)).astype(np.float32)
        X["promo_c"] = cen(X["promo"].to_numpy()).astype(np.float32)
        X["neu_gbd_c"] = cen(X["neu_gbd"].to_numpy()).astype(np.float32)
        X["disp_c"] = cen(X["disp"].to_numpy()).astype(np.float32)
        for i in range(len(self.B)):
            X[f"dc_{i}"] = cen(X[f"d_{i}"].to_numpy()).astype(np.float32)
        dim = f["date"].dt.days_in_month.to_numpy()
        X["to_eom"] = (dim - f["dom"].to_numpy()).astype(np.float32)
        X["payday"] = (np.isin(f["dom"].to_numpy(), [1, 15, 16]).astype(np.int32) + (X["to_eom"].to_numpy() == 0)).astype(np.float32)

        # V3 long-history shape features
        H = self._hist_shape(w, f)
        for c_ in H.columns:
            X[c_] = H[c_].to_numpy()
        X["trend_h"] = ((f["m7"].to_numpy() - f["m28"].to_numpy()) * (f["h"].to_numpy() - 8.5) / 8.0).astype(np.float32)

        if mode == "v6":
            sn = self.shapes["s2orig"][w]
            X["shn"] = sn.astype(np.float32)
            X["shx"] = (sn - pb_c).astype(np.float32)
        elif mode == "v7":
            s_lgb = self.shapes["v7_lgb"][w]
            s_xgb = self.shapes["v7_xgb"][w]
            s_nn = self.shapes["v7_nn"][w]
            s_orig = self.shapes["s2orig"][w]
            s_ens = 0.55 * s_lgb + 0.35 * s_xgb + 0.10 * s_nn
            X["sh_lgb"] = s_lgb.astype(np.float32)
            X["sh_xgb"] = s_xgb.astype(np.float32)
            X["sh_nn"] = s_nn.astype(np.float32)
            X["sh_orig"] = s_orig.astype(np.float32)
            X["sh_ens"] = s_ens.astype(np.float32)
            X["shx_lgb"] = (s_lgb - pb_c).astype(np.float32)
            X["shx_xgb"] = (s_xgb - pb_c).astype(np.float32)
            X["shx_nn"] = (s_nn - pb_c).astype(np.float32)
            X["shx_orig"] = (s_orig - pb_c).astype(np.float32)
            X["shx_ens"] = (s_ens - pb_c).astype(np.float32)
            X["sh_disp"] = np.std(np.vstack([s_lgb, s_xgb, s_nn]), axis=0).astype(np.float32)
            X["sh_nn_tree"] = (s_nn - 0.5 * (s_lgb + s_xgb)).astype(np.float32)
            X["sh_v7_vs_s2"] = (s_ens - s_orig).astype(np.float32)
            # Rich V7 centered context
            ext = self.extra_ctx[w]
            for c_ in ext.columns:
                X[c_] = ext[c_].to_numpy()
        return X


def load_top5_optuna_cfgs(B_len: int) -> list[dict]:
    branch = [f"d_{i}" for i in range(B_len)]
    groups = {
        "branch": branch,
        "hist": ["pb_m7", "pb_m14", "pb_m28", "pb_m56", "pb_sdow_mean", "pb_last1", "pb_ly364", "m7_m28", "m28_m56"],
        "promo": ["promo", "promo28", "dpromo", "dpromo_ser"],
        "cal": ["dom", "hol_nat", "hol_loc"],
        "ids": ["store", "city", "cluster"],
    }
    d = pd.read_csv(V6_DIR / "pp" / "ml" / "out" / "search_trials_v2.csv").sort_values("value")
    cfgs = []
    for _, r in d.head(5).iterrows():
        drop_cols = [c for g in ("branch", "hist", "promo", "cal", "ids") if r[f"params_drop_{g}"] for c in groups[g]]
        cfgs.append(
            dict(
                level=str(r["params_level"]),
                prm=dict(
                    lr=0.03,
                    leaves=int(r["params_leaves"]),
                    mdl=int(r["params_mdl"]),
                    ff=float(r["params_ff"]),
                    l2=float(r["params_l2"]),
                    clip=float(r["params_clip"]),
                ),
                rounds=int(r["params_rounds"]),
                drop=drop_cols,
            )
        )
    return cfgs


def fit_predict_lgb_top5(
    X_dict: dict[str, pd.DataFrame],
    y_dict: dict[str, np.ndarray],
    pb_dict: dict[str, np.ndarray],
    m_dict: dict[str, np.ndarray],
    key_dict: dict[str, np.ndarray],
    train_wins: list[str],
    eval_X_list: list[tuple[str, pd.DataFrame, np.ndarray]],
    cfgs: list[dict],
    seeds: tuple[int, ...] = (0, 1),
) -> dict[str, np.ndarray]:
    """Train Top-5 Optuna LightGBM configs x seeds on `train_wins`, return zero-centered preds for each eval target."""
    X_tr = pd.concat([X_dict[w][m_dict[w]] for w in train_wins], ignore_index=True)
    r_raw = np.concatenate([(y_dict[w] - pb_dict[w])[m_dict[w]] for w in train_wins])
    k_tr = np.concatenate([key_dict[w][m_dict[w]] for w in train_wins])
    r_cen = series_center(r_raw, k_tr)

    acc = {tag: np.zeros(len(Xe), dtype=np.float64) for tag, Xe, _ in eval_X_list}
    total = len(cfgs) * len(seeds)
    for cfg in cfgs:
        cols = [c for c in X_tr.columns if c not in cfg["drop"]]
        cat = [c for c in CAT_COLS if c in cols]
        prm_base = cfg["prm"]
        yy = np.clip(r_cen, -prm_base["clip"], prm_base["clip"])
        for seed in seeds:
            p = dict(
                objective="l2", learning_rate=prm_base["lr"], num_leaves=prm_base["leaves"],
                min_data_in_leaf=prm_base["mdl"], feature_fraction=prm_base["ff"],
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=prm_base["l2"],
                max_cat_to_onehot=8, cat_smooth=50, verbose=-1, num_threads=N_THREADS, seed=seed,
            )
            ds = lgb.Dataset(X_tr[cols], yy, categorical_feature=cat, free_raw_data=True)
            mdl = lgb.train(p, ds, num_boost_round=cfg["rounds"])
            for tag, Xe, ke in eval_X_list:
                a = mdl.predict(Xe[cols])
                acc[tag] += series_center(a, ke) / total
    return acc


def fit_predict_xgb_l2(
    X_dict: dict[str, pd.DataFrame],
    y_dict: dict[str, np.ndarray],
    pb_dict: dict[str, np.ndarray],
    m_dict: dict[str, np.ndarray],
    key_dict: dict[str, np.ndarray],
    train_wins: list[str],
    eval_X_list: list[tuple[str, pd.DataFrame, np.ndarray]],
    seeds: tuple[int, ...] = (11, 22),
) -> dict[str, np.ndarray]:
    """Regularized depth-wise hist XGBoost Layer-2 learner (orthogonal to leaf-wise LGBM)."""
    X_tr = pd.concat([X_dict[w][m_dict[w]] for w in train_wins], ignore_index=True)
    r_raw = np.concatenate([(y_dict[w] - pb_dict[w])[m_dict[w]] for w in train_wins])
    k_tr = np.concatenate([key_dict[w][m_dict[w]] for w in train_wins])
    r_cen = np.clip(series_center(r_raw, k_tr), -3.0, 3.0)

    # Drop raw level features just like Optuna preferred (keep centered shape + branch + V7 features)
    drop_raw = {"pb", "pb_m7", "pb_m14", "pb_m28", "pb_m56", "pb_sdow_mean", "pb_last1", "pb_ly364", "promo", "promo28", "dom"}
    cols = [c for c in X_tr.columns if c not in drop_raw]
    ftypes = ["c" if c in CAT_COLS else "q" for c in cols]
    dtr = xgb.DMatrix(X_tr[cols].to_numpy(dtype=np.float32), label=r_cen.astype(np.float32), feature_names=cols, feature_types=ftypes, enable_categorical=True)
    devs = {
        tag: (xgb.DMatrix(Xe[cols].to_numpy(dtype=np.float32), feature_names=cols, feature_types=ftypes, enable_categorical=True), ke)
        for tag, Xe, ke in eval_X_list
    }

    configs = [
        dict(max_depth=5, learning_rate=0.03, min_child_weight=800, subsample=0.75, colsample_bytree=0.55, reg_lambda=40.0, rounds=360),
        dict(max_depth=6, learning_rate=0.025, min_child_weight=1200, subsample=0.75, colsample_bytree=0.50, reg_lambda=60.0, rounds=420),
    ]
    acc = {tag: np.zeros(len(Xe), dtype=np.float64) for tag, Xe, _ in eval_X_list}
    total = len(configs) * len(seeds)
    for cfg in configs:
        rounds = cfg["rounds"]
        for seed in seeds:
            prm = dict(
                objective="reg:squarederror", tree_method="hist", max_bin=128, max_cat_to_onehot=8,
                nthread=N_THREADS, seed=seed, **{k: v for k, v in cfg.items() if k != "rounds"},
            )
            bst = xgb.train(prm, dtr, num_boost_round=rounds)
            for tag, (dev, ke) in devs.items():
                a = bst.predict(dev)
                acc[tag] += series_center(a, ke) / total
    return acc


def fit_predict_catboost_l2(
    X_dict: dict[str, pd.DataFrame],
    y_dict: dict[str, np.ndarray],
    pb_dict: dict[str, np.ndarray],
    m_dict: dict[str, np.ndarray],
    key_dict: dict[str, np.ndarray],
    train_wins: list[str],
    eval_X_list: list[tuple[str, pd.DataFrame, np.ndarray]],
    seeds: tuple[int, ...] = (31, 42),
) -> dict[str, np.ndarray]:
    """Regularized oblivious-tree CatBoost Layer-2 learner on centered shape features."""
    X_tr = pd.concat([X_dict[w][m_dict[w]] for w in train_wins], ignore_index=True)
    r_raw = np.concatenate([(y_dict[w] - pb_dict[w])[m_dict[w]] for w in train_wins])
    k_tr = np.concatenate([key_dict[w][m_dict[w]] for w in train_wins])
    r_cen = np.clip(series_center(r_raw, k_tr), -3.0, 3.0)

    drop_raw = {"pb", "pb_m7", "pb_m14", "pb_m28", "pb_m56", "pb_sdow_mean", "pb_last1", "pb_ly364", "promo", "promo28", "dom"}
    cols = [c for c in X_tr.columns if c not in drop_raw]
    cat = [c for c in CAT_COLS if c in cols]

    def prep(df: pd.DataFrame) -> pd.DataFrame:
        z = df[cols].copy()
        for c in cat:
            z[c] = z[c].astype(np.int32)
        return z

    X_tr_p = prep(X_tr)
    eval_p = {tag: (prep(Xe), ke) for tag, Xe, ke in eval_X_list}
    acc = {tag: np.zeros(len(Xe), dtype=np.float64) for tag, Xe, _ in eval_X_list}
    for seed in seeds:
        cb = CatBoostRegressor(
            iterations=650, learning_rate=0.04, depth=6, l2_leaf_reg=35.0,
            min_data_in_leaf=500, rsm=0.6, loss_function="RMSE",
            random_seed=seed, verbose=0, thread_count=N_THREADS,
        )
        cb.fit(X_tr_p, r_cen, cat_features=cat)
        for tag, (Xep, ke) in eval_p.items():
            a = cb.predict(Xep)
            acc[tag] += series_center(a, ke) / len(seeds)
    return acc


def summarize_oos(
    label: str,
    adjs_pb: dict[str, np.ndarray],
    adjs_v23: dict[str, np.ndarray],
    fr: dict,
    v23m: dict[str, np.ndarray],
    alphas=(0.5, 0.6, 0.7),
):
    print(f"\n--- {label} ---", flush=True)
    for a in alphas:
        d_in = []
        d_kag = []
        for w in INNER:
            f = fr[w][0].reset_index(drop=True)
            m = f["clean"].to_numpy()
            y = f["ly"].to_numpy()
            pb = np.maximum(f["pb"].to_numpy(), 0.0)
            dw = rmsle(y[m], np.maximum(pb + a * adjs_pb[w], 0.0)[m]) - rmsle(y[m], pb[m])
            d_in.append(dw)
            if w in KAG_STYLE:
                d_kag.append(dw)
        # Holdout test (all + non-holiday)
        ft = fr[HOLDOUT][0].reset_index(drop=True)
        mt = ft["clean"].to_numpy()
        yt = ft["ly"].to_numpy()
        pbt = np.maximum(ft["pb"].to_numpy(), 0.0)
        d_te = rmsle(yt[mt], np.maximum(pbt + a * adjs_pb[HOLDOUT], 0.0)[mt]) - rmsle(yt[mt], pbt[mt])
        nh = mt & (ft["hol_nat"].to_numpy() == 0) & (~ft["date"].isin([pd.Timestamp("2017-08-12"), pd.Timestamp("2017-08-13")]).to_numpy())
        d_te_nh = rmsle(yt[nh], np.maximum(pbt + a * adjs_pb[HOLDOUT], 0.0)[nh]) - rmsle(yt[nh], pbt[nh])

        # Direct v23m OOS on val1, val2, test (noSCH vs withSCH)
        v23_ns, v23_all = {}, {}
        for w in ("val1", "val2", "test"):
            fw = fr[w][0].reset_index(drop=True)
            yw = fw["ly"].to_numpy()
            bw = np.maximum(v23m[w], 0.0)
            sch = (fw["family"] == SCH).to_numpy()
            b0 = rmsle(yw, bw)
            v23_ns[w] = rmsle(yw, np.maximum(bw + a * np.where(sch, 0.0, adjs_v23[w]), 0.0)) - b0
            v23_all[w] = rmsle(yw, np.maximum(bw + a * adjs_v23[w], 0.0)) - b0

        n_bet = sum(x < 0 for x in d_in)
        print(
            f"  a={a:.1f} | CV7={np.mean(d_in):+.6f} ({n_bet}/7, max={np.max(d_in):+.5f}) "
            f"| KStyle4={np.mean(d_kag):+.6f} | HoldTest={d_te:+.6f} (nonHol={d_te_nh:+.6f}) "
            f"| v23m_noSCH[V1:{v23_ns['val1']:+.5f} V2:{v23_ns['val2']:+.5f} TE:{v23_ns['test']:+.5f}] "
            f"| v23m_wSCH[V2:{v23_all['val2']:+.5f} TE:{v23_all['test']:+.5f}]",
            flush=True,
        )


def main():
    t0 = time.perf_counter()
    z = pickle.load(open(V6_DIR / "pp" / "ml" / "frames_ml.pkl", "rb"))
    fr, B = z["frames"], z["B"]
    v23m = {w: np.load(V23M_DIR / f"v23m_{w}.npy") for w in ("val1", "val2", "test", "kag")}

    P = load_panel_tensors()
    extra_ctx = extract_v7_extra_context(P, fr)
    del P
    gc.collect()

    fe = FeatureEngine(fr, B, extra_ctx)
    cfgs = load_top5_optuna_cfgs(len(B))

    y_dict, pb_dict, m_dict, key_dict = {}, {}, {}, {}
    for w in LABELED + ["kag"]:
        f = fr[w][0].reset_index(drop=True)
        key_dict[w] = make_win_keys(f, w)
        pb_dict[w] = np.maximum(f["pb"].to_numpy(), 0.0)
        m_dict[w] = f["clean"].to_numpy()
        if w != "kag":
            y_dict[w] = f["ly"].to_numpy()

    # Build feature matrices for all 3 modes: v3, v6, v7 (plus v23m-base eval matrices for val1/val2/test/kag)
    print("\n[FEAT] Building feature tables for v3, v6, v7...", flush=True)
    X_by_mode = {}
    Xv23_by_mode = {}
    for mode in ("v3", "v6", "v7"):
        X_by_mode[mode] = {w: fe.build_X(w, mode) for w in LABELED + ["kag"]}
        Xv23_by_mode[mode] = {w: fe.build_X(w, mode, pb_override=v23m[w]) for w in ("val1", "val2", "test", "kag")}
        print(f"  mode={mode}: {X_by_mode[mode]['kag'].shape[1]} features ready", flush=True)

    # Evaluate each model family strictly via 7-window LOWO CV + holdout test + final 8-window fit for kag
    results_pb: dict[str, dict[str, np.ndarray]] = {}
    results_v23: dict[str, dict[str, np.ndarray]] = {}
    kag_pb: dict[str, np.ndarray] = {}
    kag_v23: dict[str, np.ndarray] = {}

    jobs = [
        ("V3c_repro", "v3", "lgb"),
        ("V6_repro",  "v6", "lgb"),
        ("V7_LGBM",   "v7", "lgb"),
        ("V7_XGB",    "v7", "xgb"),
        ("V7_CatB",   "v7", "cb"),
    ]

    for name, mode, learner in jobs:
        tj = time.perf_counter()
        Xm = X_by_mode[mode]
        Xv23 = Xv23_by_mode[mode]
        fn_pack = OUT_DIR / f"l2_pack_{name}.pkl"
        if fn_pack.exists():
            pk = pickle.load(open(fn_pack, "rb"))
            results_pb[name], results_v23[name], kag_pb[name], kag_v23[name] = pk["pb"], pk["v23"], pk["kag_pb"], pk["kag_v23"]
            print(f"[SKIP] Loaded cached {name}", flush=True)
            continue

        print(f"\n[TRAIN] Running strict LOWO + Holdout + Full-8-window KAG for {name}...", flush=True)
        res_pb, res_v23 = {}, {}
        fn_fit = {"lgb": fit_predict_lgb_top5, "xgb": fit_predict_xgb_l2, "cb": fit_predict_catboost_l2}[learner]

        # 1) 7 inner LOWO folds
        for w in INNER:
            tr_ws = [x for x in INNER if x != w]
            eval_list = [(f"pb_{w}", Xm[w], key_dict[w])]
            if w in ("val1", "val2"):
                eval_list.append((f"v23_{w}", Xv23[w], key_dict[w]))
            preds = fn_fit(Xm, y_dict, pb_dict, m_dict, key_dict, tr_ws, eval_list, cfgs) if learner == "lgb" else fn_fit(Xm, y_dict, pb_dict, m_dict, key_dict, tr_ws, eval_list)
            res_pb[w] = preds[f"pb_{w}"]
            if w in ("val1", "val2"):
                res_v23[w] = preds[f"v23_{w}"]

        # 2) Untouched Holdout `test` (trained strictly on 7 INNER windows)
        eval_te = [("pb_test", Xm[HOLDOUT], key_dict[HOLDOUT]), ("v23_test", Xv23[HOLDOUT], key_dict[HOLDOUT])]
        preds_te = fn_fit(Xm, y_dict, pb_dict, m_dict, key_dict, INNER, eval_te, cfgs) if learner == "lgb" else fn_fit(Xm, y_dict, pb_dict, m_dict, key_dict, INNER, eval_te)
        res_pb[HOLDOUT] = preds_te["pb_test"]
        res_v23[HOLDOUT] = preds_te["v23_test"]

        # 3) Final KAG fit on ALL 8 LABELED windows
        eval_k = [("pb_kag", Xm["kag"], key_dict["kag"]), ("v23_kag", Xv23["kag"], key_dict["kag"])]
        preds_k = fn_fit(Xm, y_dict, pb_dict, m_dict, key_dict, LABELED, eval_k, cfgs) if learner == "lgb" else fn_fit(Xm, y_dict, pb_dict, m_dict, key_dict, LABELED, eval_k)

        results_pb[name], results_v23[name] = res_pb, res_v23
        kag_pb[name], kag_v23[name] = preds_k["pb_kag"], preds_k["v23_kag"]
        pickle.dump(dict(pb=res_pb, v23=res_v23, kag_pb=kag_pb[name], kag_v23=kag_v23[name]), open(fn_pack, "wb"))
        print(f"  [{name}] finished in {time.perf_counter()-tj:.1f}s", flush=True)

    # Create V6b exact repro = 0.5*(V6_repro + V3c_repro) and V7 ensembles!
    def blend_models(weights: dict[str, float]):
        pb_b = {w: sum(wt * results_pb[m][w] for m, wt in weights.items()) for w in LABELED}
        v23_b = {w: sum(wt * results_v23[m][w] for m, wt in weights.items()) for w in ("val1", "val2", "test")}
        kpb_b = sum(wt * kag_pb[m] for m, wt in weights.items())
        kv23_b = sum(wt * kag_v23[m] for m, wt in weights.items())
        return pb_b, v23_b, kpb_b, kv23_b

    combos = {
        "BASELINE_V3c":         {"V3c_repro": 1.0},
        "BASELINE_V6b_repro":   {"V6_repro": 0.5, "V3c_repro": 0.5},
        "V7_LGBM_pure":         {"V7_LGBM": 1.0},
        "V7_XGB_pure":          {"V7_XGB": 1.0},
        "V7_CatB_pure":         {"V7_CatB": 1.0},
        "V7_LGB_XGB_60_40":     {"V7_LGBM": 0.60, "V7_XGB": 0.40},
        "V7_TRIO_50_30_20":     {"V7_LGBM": 0.50, "V7_XGB": 0.30, "V7_CatB": 0.20},
        "V7_TRIO_plus_V3c":     {"V7_LGBM": 0.40, "V7_XGB": 0.25, "V7_CatB": 0.15, "V3c_repro": 0.20},
        "V7_LGB_plus_V3c_50":   {"V7_LGBM": 0.50, "V3c_repro": 0.50},
    }

    print("\n================ STRICT OOS LAYER-2 COMPARISON (LOWO 7-WIN + HOLDOUT TEST + v23m) ================", flush=True)
    saved_kag = {}
    for cname, wts in combos.items():
        pb_b, v23_b, kpb_b, kv23_b = blend_models(wts)
        summarize_oos(cname, pb_b, v23_b, fr, v23m, alphas=(0.5, 0.6, 0.7))
        saved_kag[cname] = (kpb_b, kv23_b)

    # Check exact correlation of our V6b_repro vs origin/main's adj_V6b_oldfeat & adj_V6b_v23feat!
    ref_dir = ROOT / "submissions" / "main_v6b_ref"
    ref_old = np.load(ref_dir / "adj_V6b_oldfeat.npy")
    ref_v23 = np.load(ref_dir / "adj_V6b_v23feat.npy")
    print("\n=== CORRELATION CHECK ON KAG VS ORIGIN/MAIN V6b ===")
    for cname in ("BASELINE_V6b_repro", "V7_LGBM_pure", "V7_TRIO_50_30_20", "V7_TRIO_plus_V3c"):
        kpb, kv23 = saved_kag[cname]
        print(
            f"  {cname:22s} | corr(kpb, ref_old)={np.corrcoef(kpb, ref_old)[0,1]:.4f} "
            f"| corr(kv23, ref_v23)={np.corrcoef(kv23, ref_v23)[0,1]:.4f} "
            f"| RMS(0.6*(kv23 - ref_v23))={np.sqrt(np.mean((0.6*(kv23 - ref_v23))**2)):.5f}",
            flush=True,
        )

    # Save kag adjustments for export step
    np.savez(
        OUT_DIR / "kag_v7_adjustments.npz",
        **{f"{k}__pb": v[0] for k, v in saved_kag.items()},
        **{f"{k}__v23m": v[1] for k, v in saved_kag.items()},
    )
    print(f"\n[DONE] Layer-2 V7 evaluation & KAG adjustments saved in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
