"""Layer-2 Shape-V8 Multi-Architecture Stack (LGBM + XGB + CatBoost + PyTorch Neural L2).

Upgrades over Shape-V7 Layer-2:
  1. Uses ALL 4 new recency-weighted Shape-V8 standalone architectures (`v8_lgb`, `v8_xgb`, `v8_cb`, `v8_nn`)
     PLUS `v7_lgb` and `s2_orig` (allowing Layer-2 to combine recency-weighted V8 + uniform V7 + original s2!).
  2. Adds new V8 centered context features (12-month DOM/payday profiles, 180d empirical promo elasticity,
     2-day promo & holiday lead/lag, promo onset flag, series 28d volatility `std28`).
  3. Compares `V8_full` vs `V8_clean` (pruned pure centered features without raw level noise!).
  4. Adds a 4th orthogonal Layer-2 learner: `V8_L2_Neural` (PyTorch Entity-Embedded Residual MLP with
     exact per-series zero-mean projection inside forward pass!).

Strictly evaluates on 7-window LOWO CV + `KStyle4` + `p16b` + untouched Holdout `test` + direct `v23m` OOS.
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
import torch
import torch.nn as nn
import xgboost as xgb
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent.parent
V6_DIR = ROOT / "shape_v7" / "ml_tang2_v6b"
V7_OUT = ROOT / "shape_v7" / "out"
V8_OUT = ROOT / "shape_v8" / "out"
V23M_DIR = ROOT / "shape_v7" / "v23m_aligned"
V8_OUT.mkdir(parents=True, exist_ok=True)

N_THREADS = min(16, os.cpu_count() or 8)
torch.set_num_threads(N_THREADS)

SCH = "SCHOOL AND OFFICE SUPPLIES"
LABELED = ["p16a", "p16c", "p16b", "p17h2", "p17h1", "val1", "val2", "test"]
INNER = [w for w in LABELED if w != "test"]
HOLDOUT = "test"
KAG_STYLE = ["p16b", "p16c", "p17h1", "p17h2"]
CAT_COLS = ["fam", "store", "city", "stype", "cluster"]

sys.path.insert(0, str(ROOT / "shape_v7"))
sys.path.insert(0, str(ROOT / "shape_v8"))
from train_shape_v7_models import CHK, load_panel_tensors  # noqa: E402
from train_shape_v8_models import FEAT_NAMES as V8_FEATS, _dom_bucket_arr, build_v8_cutoff_arrays  # noqa: E402


def rmsle(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def series_center(arr: np.ndarray, keys: np.ndarray) -> np.ndarray:
    return arr - pd.Series(arr).groupby(keys).transform("mean").to_numpy(dtype=np.float64)


def make_win_keys(f: pd.DataFrame, w: str) -> np.ndarray:
    return (f"{w}|" + f["family"].astype(str) + "|" + f["store_nbr"].astype(str)).to_numpy()


def extract_v8_extra_context(P: dict, fr: dict) -> dict[str, pd.DataFrame]:
    """Extract all new V8 centered context columns strictly aligned to frames_ml."""
    wanted = [
        "dsp", "is_eom_c", "hn_m1_c", "hn_p1_c", "hn_m2_c", "hn_p2_c",
        "hl_m1_c", "hl_p1_c", "hb_c", "p8_med", "ps8", "pf8", "pc8",
        "dom_prof_ser", "dom_prof_st", "dom_prof_fam",
        "tx_p8", "ly_dom_c",
        "pr_m1_c", "pr_p1_c", "pr_m2_c", "pr_p2_c",
        "pr_store_c", "pr_fam_c", "pr_anom", "pr_elast_pred", "pr_onset", "std28",
    ]
    idx_map = {f"v8_{c}": V8_FEATS.index(c) for c in wanted}
    dom_bkt = _dom_bucket_arr(P["dates"])
    s_map = {s: i for i, s in enumerate(P["S"])}
    f_map = {f: i for i, f in enumerate(P["F"])}
    out = {}
    for w in LABELED + ["kag"]:
        c_win = P["D"][pd.Timestamp(CHK[w])]
        Xg, _, _ = build_v8_cutoff_arrays(P, dom_bkt, c_win, with_y=False)
        f = fr[w][0].reset_index(drop=True)
        T_dates = P["dates"][c_win + 1 : c_win + 17]
        d_map = {d: i for i, d in enumerate(T_dates)}
        di = f["date"].map(d_map).to_numpy()
        si = f["store_nbr"].map(s_map).to_numpy()
        fi = f["family"].map(f_map).to_numpy()
        cols_d = {name: Xg[di, si, fi, idx].astype(np.float32) for name, idx in idx_map.items()}
        out[w] = pd.DataFrame(cols_d, index=f.index)
    return out


class V8FeatureEngine:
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

        # Load V8 (4-arch) + V7 + s2 standalone shapes
        self.shapes = {}
        for m in ("v8_lgb", "v8_xgb", "v8_cb", "v8_nn"):
            self.shapes[m] = {w: np.load(V8_OUT / f"shape_{m}_{w}.npy") for w in LABELED + ["kag"]}
        for m in ("s2orig", "v7_lgb", "v7_xgb"):
            self.shapes[m] = {w: np.load(V7_OUT / f"shape_{m}_{w}.npy") for w in LABELED + ["kag"]}

    def _hist_shape(self, w: str, f: pd.DataFrame) -> pd.DataFrame:
        if w in self._hs_cache:
            return self._hs_cache[w]
        c = f["date"].min() - pd.Timedelta(days=1)
        g = self.TR[(self.TR["date"] > c - pd.Timedelta(days=56)) & (self.TR["date"] <= c)]
        dow = f["date"].dt.dayofweek.to_numpy()
        s8 = g.groupby(["store_nbr", "family", "dow"])["l"].mean() - g.groupby(["store_nbr", "family"])["l"].mean()
        fm = g.groupby(["family", "dow"])["l"].mean() - g.groupby("family")["l"].mean()
        t = self.TX[(self.TX["date"] > c - pd.Timedelta(days=56)) & (self.TX["date"] <= c)]
        tm = t.groupby(["store_nbr", "dow"])["lt"].mean() - t.groupby("store_nbr")["lt"].mean()
        l2 = self.TR[["date", "store_nbr", "family", "l"]].copy()
        l2["date"] = l2["date"] + pd.Timedelta(days=728)
        v = f[["date", "store_nbr", "family"]].merge(l2, on=["date", "store_nbr", "family"], how="left")["l"].fillna(0).to_numpy()
        out = pd.DataFrame({
            "dow8_ser": pd.Series(list(zip(f["store_nbr"], f["family"], dow))).map(s8).fillna(0).to_numpy(dtype=np.float32),
            "dow8_fam": pd.Series(list(zip(f["family"], dow))).map(fm).fillna(0).to_numpy(dtype=np.float32),
            "dow8_txn": pd.Series(list(zip(f["store_nbr"], dow))).map(tm).fillna(0).to_numpy(dtype=np.float32),
            "ly728_c": (v - pd.Series(v).groupby([f["store_nbr"].to_numpy(), f["family"].to_numpy()]).transform("mean").to_numpy()).astype(np.float32),
        }, index=f.index)
        self._hs_cache[w] = out
        return out

    def build_X(self, w: str, pb_override: np.ndarray | None = None) -> pd.DataFrame:
        f, M = self.fr[w]
        f = f.reset_index(drop=True)
        pb = np.maximum(pb_override if pb_override is not None else f["pb"].to_numpy(), 0.0)
        key = [f["store_nbr"].to_numpy(), f["family"].to_numpy()]
        cen = lambda v: v - pd.Series(v).groupby(key).transform("mean").to_numpy()

        pb_c = cen(pb)
        promo = np.log1p(f["onpromotion"].to_numpy())
        promo28 = np.log1p(f["promo28"].to_numpy())
        sp = f.groupby(["store_nbr", "family"])["onpromotion"].transform("mean").to_numpy()
        neu_gbd = f["neu"].to_numpy() - f["gbd"].to_numpy()
        dim = f["date"].dt.days_in_month.to_numpy()
        to_eom = dim - f["dom"].to_numpy()

        cols = {
            "fam": f["family"].map(self.FAM).to_numpy(dtype=np.int32),
            "store": f["store_nbr"].to_numpy(dtype=np.int32),
            "city": f["city"].map(self.CITY).to_numpy(dtype=np.int32),
            "stype": f["type"].map(self.TYPE).to_numpy(dtype=np.int32),
            "cluster": f["cluster"].to_numpy(dtype=np.int32),
            "h": f["h"].to_numpy(dtype=np.float32),
            "dow": f["dow"].to_numpy(dtype=np.float32),
            "dom": f["dom"].to_numpy(dtype=np.float32),
            "hol_nat": f["hol_nat"].to_numpy(dtype=np.float32),
            "hol_loc": f["hol_loc"].to_numpy(dtype=np.float32),
            "pb": pb.astype(np.float32),
            "m7_m28": (f["m7"].to_numpy() - f["m28"].to_numpy()).astype(np.float32),
            "m28_m56": (f["m28"].to_numpy() - f["m56"].to_numpy()).astype(np.float32),
            "zero56": f["zero56"].to_numpy(dtype=np.float32),
            "txn28": f["txn28"].to_numpy(dtype=np.float32),
            "promo": promo.astype(np.float32),
            "promo28": promo28.astype(np.float32),
            "dpromo": (promo - promo28).astype(np.float32),
            "dpromo_ser": (np.log1p(sp) - promo28).astype(np.float32),
            "gd28": f["gd28"].to_numpy(dtype=np.float32),
            "disp": f["disp"].to_numpy(dtype=np.float32),
            "neu_gbd": neu_gbd.astype(np.float32),
            "pb_c": pb_c.astype(np.float32),
            "sdow_c": (f["sdow_mean"].to_numpy() - f["m28"].to_numpy()).astype(np.float32),
            "ly364_c": cen(np.nan_to_num(f["ly364"].to_numpy(), nan=0.0)).astype(np.float32),
            "promo_c": cen(promo).astype(np.float32),
            "neu_gbd_c": cen(neu_gbd).astype(np.float32),
            "disp_c": cen(f["disp"].to_numpy()).astype(np.float32),
            "to_eom": to_eom.astype(np.float32),
            "payday": (np.isin(f["dom"].to_numpy(), [1, 15, 16]).astype(np.int32) + (to_eom == 0)).astype(np.float32),
            "trend_h": ((f["m7"].to_numpy() - f["m28"].to_numpy()) * (f["h"].to_numpy() - 8.5) / 8.0).astype(np.float32),
        }
        cols["shape_gap"] = (pb_c - cen(np.nan_to_num(cols["sdow_c"]))).astype(np.float32)
        for c in ("m7", "m14", "m28", "m56", "sdow_mean", "last1", "ly364"):
            cols[f"pb_{c}"] = (pb - f[c].to_numpy()).astype(np.float32)
        for i in range(len(self.B)):
            di = M[i] - pb
            cols[f"d_{i}"] = di.astype(np.float32)
            cols[f"dc_{i}"] = cen(di).astype(np.float32)

        # V8 4-Arch + V7 + s2 standalone shape features & exact gaps vs pb_c!
        s8_lgb = self.shapes["v8_lgb"][w]
        s8_xgb = self.shapes["v8_xgb"][w]
        s8_cb = self.shapes["v8_cb"][w]
        s8_nn = self.shapes["v8_nn"][w]
        s7_lgb = self.shapes["v7_lgb"][w]
        s7_xgb = self.shapes["v7_xgb"][w]
        s2_o = self.shapes["s2orig"][w]

        s8_ens = 0.35 * s8_lgb + 0.25 * s8_xgb + 0.20 * s8_cb + 0.20 * s8_nn
        s_all = 0.70 * s8_ens + 0.20 * (0.6 * s7_lgb + 0.4 * s7_xgb) + 0.10 * s2_o
        cols.update({
            "sh8_lgb": s8_lgb.astype(np.float32),
            "sh8_xgb": s8_xgb.astype(np.float32),
            "sh8_cb": s8_cb.astype(np.float32),
            "sh8_nn": s8_nn.astype(np.float32),
            "sh8_ens": s8_ens.astype(np.float32),
            "sh_all": s_all.astype(np.float32),
            "sh7_lgb": s7_lgb.astype(np.float32),
            "sh2_o": s2_o.astype(np.float32),
            "shx8_lgb": (s8_lgb - pb_c).astype(np.float32),
            "shx8_xgb": (s8_xgb - pb_c).astype(np.float32),
            "shx8_cb": (s8_cb - pb_c).astype(np.float32),
            "shx8_nn": (s8_nn - pb_c).astype(np.float32),
            "shx8_ens": (s8_ens - pb_c).astype(np.float32),
            "shx_all": (s_all - pb_c).astype(np.float32),
            "shx7_lgb": (s7_lgb - pb_c).astype(np.float32),
            "shx2_o": (s2_o - pb_c).astype(np.float32),
            "sh8_disp": np.std(np.vstack([s8_lgb, s8_xgb, s8_cb, s8_nn]), axis=0).astype(np.float32),
            "sh8_nn_vs_tree": (s8_nn - (s8_lgb + s8_xgb + s8_cb) / 3.0).astype(np.float32),
            "sh8_rec_vs_unif": (s8_lgb - s7_lgb).astype(np.float32),
        })
        return pd.concat([pd.DataFrame(cols, index=f.index), self._hist_shape(w, f), self.extra_ctx[w]], axis=1)


# Pruned pure-centered column filter (drops raw level features that add cross-window shift noise)
DROP_RAW_LEVEL = {
    "pb", "pb_m7", "pb_m14", "pb_m28", "pb_m56", "pb_sdow_mean", "pb_last1", "pb_ly364",
    "promo", "promo28", "dom", *[f"d_{i}" for i in range(22)],
}


def fit_predict_lgb_v8(X_d, y_d, pb_d, m_d, k_d, train_wins, eval_list, pruned=False, seeds=(0, 1)):
    X_tr = pd.concat([X_d[w][m_d[w]] for w in train_wins], ignore_index=True)
    r_raw = np.concatenate([(y_d[w] - pb_d[w])[m_d[w]] for w in train_wins])
    k_tr = np.concatenate([k_d[w][m_d[w]] for w in train_wins])
    r_cen = np.clip(series_center(r_raw, k_tr), -3.0, 3.0)

    cols = [c for c in X_tr.columns if (not pruned or c not in DROP_RAW_LEVEL)]
    cat = [c for c in CAT_COLS if c in cols]

    # Diverse regularized configs specifically tuned for dense centered V8 shape features
    cfgs = [
        dict(leaves=31, mdl=1200, ff=0.45, l2=30.0, rounds=360, lr=0.03),
        dict(leaves=43, mdl=2200, ff=0.55, l2=15.0, rounds=420, lr=0.03),
        dict(leaves=23, mdl=1600, ff=0.50, l2=45.0, rounds=380, lr=0.03),
        dict(leaves=55, mdl=2800, ff=0.40, l2=25.0, rounds=450, lr=0.025),
        dict(leaves=19, mdl=900,  ff=0.60, l2=60.0, rounds=340, lr=0.03),
    ]
    acc = {tag: np.zeros(len(Xe), dtype=np.float64) for tag, Xe, _ in eval_list}
    total = len(cfgs) * len(seeds)
    for cfg in cfgs:
        for seed in seeds:
            p = dict(
                objective="l2", learning_rate=cfg["lr"], num_leaves=cfg["leaves"],
                min_data_in_leaf=cfg["mdl"], feature_fraction=cfg["ff"],
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=cfg["l2"],
                max_cat_to_onehot=8, cat_smooth=50, verbose=-1, num_threads=N_THREADS, seed=seed,
            )
            ds = lgb.Dataset(X_tr[cols], r_cen, categorical_feature=cat, free_raw_data=True)
            mdl = lgb.train(p, ds, num_boost_round=cfg["rounds"])
            for tag, Xe, ke in eval_list:
                acc[tag] += series_center(mdl.predict(Xe[cols]), ke) / total
    return acc


def fit_predict_xgb_v8(X_d, y_d, pb_d, m_d, k_d, train_wins, eval_list, seeds=(11, 22)):
    X_tr = pd.concat([X_d[w][m_d[w]] for w in train_wins], ignore_index=True)
    r_raw = np.concatenate([(y_d[w] - pb_d[w])[m_d[w]] for w in train_wins])
    k_tr = np.concatenate([k_d[w][m_d[w]] for w in train_wins])
    r_cen = np.clip(series_center(r_raw, k_tr), -3.0, 3.0)

    cols = [c for c in X_tr.columns if c not in DROP_RAW_LEVEL]
    ftypes = ["c" if c in CAT_COLS else "q" for c in cols]
    dtr = xgb.DMatrix(X_tr[cols].to_numpy(dtype=np.float32), label=r_cen.astype(np.float32), feature_names=cols, feature_types=ftypes, enable_categorical=True)
    devs = {
        tag: (xgb.DMatrix(Xe[cols].to_numpy(dtype=np.float32), feature_names=cols, feature_types=ftypes, enable_categorical=True), ke)
        for tag, Xe, ke in eval_list
    }
    cfgs = [
        dict(max_depth=5, learning_rate=0.03, min_child_weight=900, subsample=0.75, colsample_bytree=0.50, reg_lambda=45.0, rounds=380),
        dict(max_depth=6, learning_rate=0.025, min_child_weight=1400, subsample=0.75, colsample_bytree=0.45, reg_lambda=70.0, rounds=440),
    ]
    acc = {tag: np.zeros(len(Xe), dtype=np.float64) for tag, Xe, _ in eval_list}
    total = len(cfgs) * len(seeds)
    for cfg in cfgs:
        rounds = cfg["rounds"]
        for seed in seeds:
            prm = dict(
                objective="reg:squarederror", tree_method="hist", max_bin=128, max_cat_to_onehot=8,
                nthread=N_THREADS, seed=seed, **{k: v for k, v in cfg.items() if k != "rounds"},
            )
            bst = xgb.train(prm, dtr, num_boost_round=rounds)
            for tag, (dev, ke) in devs.items():
                acc[tag] += series_center(bst.predict(dev), ke) / total
    return acc


def fit_predict_cb_v8(X_d, y_d, pb_d, m_d, k_d, train_wins, eval_list, seeds=(31, 42)):
    X_tr = pd.concat([X_d[w][m_d[w]] for w in train_wins], ignore_index=True)
    r_raw = np.concatenate([(y_d[w] - pb_d[w])[m_d[w]] for w in train_wins])
    k_tr = np.concatenate([k_d[w][m_d[w]] for w in train_wins])
    r_cen = np.clip(series_center(r_raw, k_tr), -3.0, 3.0)

    cols = [c for c in X_tr.columns if c not in DROP_RAW_LEVEL]
    cat = [c for c in CAT_COLS if c in cols]

    def prep(df):
        z = df[cols].copy()
        for c in cat:
            z[c] = z[c].astype(np.int32)
        return z

    X_tr_p = prep(X_tr)
    eval_p = {tag: (prep(Xe), ke) for tag, Xe, ke in eval_list}
    acc = {tag: np.zeros(len(Xe), dtype=np.float64) for tag, Xe, _ in eval_list}
    for seed in seeds:
        cb = CatBoostRegressor(
            iterations=700, learning_rate=0.04, depth=6, l2_leaf_reg=40.0,
            min_data_in_leaf=500, rsm=0.55, loss_function="RMSE",
            random_seed=seed, verbose=0, thread_count=N_THREADS,
        )
        cb.fit(X_tr_p, r_cen, cat_features=cat)
        for tag, (Xep, ke) in eval_p.items():
            acc[tag] += series_center(cb.predict(Xep), ke) / len(seeds)
    return acc


# 4th Layer-2 Architecture: Entity-Embedded Residual Neural MLP (100% PyTorch, exact zero-mean!)
class L2ShapeMLP(nn.Module):
    def __init__(self, n_cont: int, d: int = 128):
        super().__init__()
        self.f_emb = nn.Embedding(33, 12)
        self.s_emb = nn.Embedding(55, 12)
        self.c_emb = nn.Embedding(25, 6)
        self.t_emb = nn.Embedding(6, 4)
        self.cl_emb = nn.Embedding(20, 6)
        self.in_proj = nn.Sequential(nn.Linear(n_cont + 40, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(0.20))
        self.blk1 = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(0.20), nn.Linear(d, d))
        self.blk2 = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(0.20), nn.Linear(d, d))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.skip = nn.Linear(n_cont, 1)

    def forward(self, cat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        e = torch.cat([self.f_emb(cat[:, 0]), self.s_emb(cat[:, 1]), self.c_emb(cat[:, 2]), self.t_emb(cat[:, 3]), self.cl_emb(cat[:, 4])], dim=-1)
        h = self.in_proj(torch.cat([x, e], dim=-1))
        h = h + self.blk1(h)
        h = h + self.blk2(h)
        return (self.head(h) + self.skip(x)).squeeze(-1)


def fit_predict_neural_v8(X_d, y_d, pb_d, m_d, k_d, train_wins, eval_list, seeds=(51, 52, 53)):
    X_tr = pd.concat([X_d[w][m_d[w]] for w in train_wins], ignore_index=True)
    r_raw = np.concatenate([(y_d[w] - pb_d[w])[m_d[w]] for w in train_wins])
    k_tr = np.concatenate([k_d[w][m_d[w]] for w in train_wins])
    r_cen = np.clip(series_center(r_raw, k_tr), -3.0, 3.0).astype(np.float32)

    cont_cols = [c for c in X_tr.columns if c not in DROP_RAW_LEVEL and c not in CAT_COLS]
    x_tr_raw = X_tr[cont_cols].to_numpy(dtype=np.float32)
    mu = np.nanmean(x_tr_raw, axis=0).astype(np.float32)
    sd = np.nanstd(x_tr_raw, axis=0).astype(np.float32)
    sd = np.where(sd < 1e-5, 1.0, sd)
    x_tr_n = np.clip(np.nan_to_num((x_tr_raw - mu) / sd, nan=0.0), -6.0, 6.0)
    cat_tr = X_tr[CAT_COLS].to_numpy(dtype=np.int64)

    eval_t = {}
    for tag, Xe, ke in eval_list:
        xe_n = np.clip(np.nan_to_num((Xe[cont_cols].to_numpy(dtype=np.float32) - mu) / sd, nan=0.0), -6.0, 6.0)
        eval_t[tag] = (torch.from_numpy(Xe[CAT_COLS].to_numpy(dtype=np.int64)), torch.from_numpy(xe_n), ke)

    acc = {tag: np.zeros(len(Xe), dtype=np.float64) for tag, Xe, _ in eval_list}
    N = len(r_cen)
    bs = 4096
    epochs = 16
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = L2ShapeMLP(n_cont=len(cont_cols), d=128)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=3e-3)
        steps = epochs * ((N + bs - 1) // bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        model.train()
        for _ in range(epochs):
            perm = rng.permutation(N)
            for i in range(0, N, bs):
                idx = perm[i : i + bs]
                pred = model(torch.from_numpy(cat_tr[idx]), torch.from_numpy(x_tr_n[idx]))
                loss = ((pred - torch.from_numpy(r_cen[idx])) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
        model.eval()
        with torch.no_grad():
            for tag, (ce, xe, ke) in eval_t.items():
                acc[tag] += series_center(model(ce, xe).numpy(), ke) / len(seeds)
    return acc


def main():
    t0 = time.perf_counter()
    z = pickle.load(open(V6_DIR / "pp" / "ml" / "frames_ml.pkl", "rb"))
    fr, B = z["frames"], z["B"]
    v23m = {w: np.load(V23M_DIR / f"v23m_{w}.npy") for w in ("val1", "val2", "test", "kag")}

    P = load_panel_tensors()
    extra_ctx = extract_v8_extra_context(P, fr)
    del P
    gc.collect()

    fe = V8FeatureEngine(fr, B, extra_ctx)
    y_d, pb_d, m_d, k_d = {}, {}, {}, {}
    for w in LABELED + ["kag"]:
        f = fr[w][0].reset_index(drop=True)
        k_d[w] = make_win_keys(f, w)
        pb_d[w] = np.maximum(f["pb"].to_numpy(), 0.0)
        m_d[w] = f["clean"].to_numpy()
        if w != "kag":
            y_d[w] = f["ly"].to_numpy()

    print("\n[V8-FEAT] Building V8 Layer-2 feature tables...", flush=True)
    X_pb = {w: fe.build_X(w) for w in LABELED + ["kag"]}
    X_v23 = {w: fe.build_X(w, pb_override=v23m[w]) for w in ("val1", "val2", "test", "kag")}
    print(f"  V8 features ready: {X_pb['kag'].shape[1]} total ({len([c for c in X_pb['kag'].columns if c not in DROP_RAW_LEVEL])} pruned centered)", flush=True)

    jobs = [
        ("V8_LGBM_full",   lambda tr, ev: fit_predict_lgb_v8(X_pb, y_d, pb_d, m_d, k_d, tr, ev, pruned=False)),
        ("V8_LGBM_clean",  lambda tr, ev: fit_predict_lgb_v8(X_pb, y_d, pb_d, m_d, k_d, tr, ev, pruned=True)),
        ("V8_XGB_clean",   lambda tr, ev: fit_predict_xgb_v8(X_pb, y_d, pb_d, m_d, k_d, tr, ev)),
        ("V8_CatB_clean",  lambda tr, ev: fit_predict_cb_v8(X_pb, y_d, pb_d, m_d, k_d, tr, ev)),
        ("V8_Neural_clean",lambda tr, ev: fit_predict_neural_v8(X_pb, y_d, pb_d, m_d, k_d, tr, ev)),
    ]

    packs = {}
    for name, fn in jobs:
        fp = V8_OUT / f"l2_pack_{name}.pkl"
        if fp.exists():
            packs[name] = pickle.load(open(fp, "rb"))
            print(f"[SKIP] Loaded cached {name}", flush=True)
            continue
        tj = time.perf_counter()
        print(f"\n[TRAIN] Strict LOWO + Holdout + KAG for {name}...", flush=True)
        res_pb, res_v23 = {}, {}
        for w in INNER:
            tr = [x for x in INNER if x != w]
            ev = [(f"pb_{w}", X_pb[w], k_d[w])]
            if w in ("val1", "val2"):
                ev.append((f"v23_{w}", X_v23[w], k_d[w]))
            p = fn(tr, ev)
            res_pb[w] = p[f"pb_{w}"]
            if w in ("val1", "val2"):
                res_v23[w] = p[f"v23_{w}"]
        pte = fn(INNER, [("pb_test", X_pb[HOLDOUT], k_d[HOLDOUT]), ("v23_test", X_v23[HOLDOUT], k_d[HOLDOUT])])
        res_pb[HOLDOUT], res_v23[HOLDOUT] = pte["pb_test"], pte["v23_test"]
        pk = fn(LABELED, [("pb_kag", X_pb["kag"], k_d["kag"]), ("v23_kag", X_v23["kag"], k_d["kag"])])
        packs[name] = dict(pb=res_pb, v23=res_v23, kag_pb=pk["pb_kag"], kag_v23=pk["v23_kag"])
        pickle.dump(packs[name], open(fp, "wb"))
        print(f"  [{name}] finished in {time.perf_counter()-tj:.1f}s", flush=True)

    # Also load V6_repro, V3c_repro, V7_LGBM, V7_XGB, V7_CatB for direct apple-to-apple comparison!
    for m in ("V3c_repro", "V6_repro", "V7_LGBM", "V7_XGB", "V7_CatB"):
        packs[m] = pickle.load(open(V7_OUT / f"l2_pack_{m}.pkl", "rb"))

    def eval_combo(label: str, wts: dict[str, float], alphas=(0.60, 0.65, 0.70)):
        print(f"\n--- {label} ---", flush=True)
        for a in alphas:
            per = {}
            for w in LABELED:
                f = fr[w][0].reset_index(drop=True)
                m = f["clean"].to_numpy(); y = f["ly"].to_numpy(); pb = np.maximum(f["pb"].to_numpy(), 0.0)
                adj = sum(wt * packs[k]["pb"][w] for k, wt in wts.items())
                per[w] = rmsle(y[m], np.maximum(pb + a * adj, 0.0)[m]) - rmsle(y[m], pb[m])
            cv7 = np.mean([per[w] for w in INNER])
            ks4 = np.mean([per[w] for w in KAG_STYLE])
            nb = sum(per[w] < 0 for w in INNER)
            v23_d = {}
            for w in ("val1", "val2", "test"):
                f = fr[w][0].reset_index(drop=True)
                y = f["ly"].to_numpy(); bw = np.maximum(v23m[w], 0.0); s = (f["family"] == SCH).to_numpy()
                adj = sum(wt * packs[k]["v23"][w] for k, wt in wts.items())
                v23_d[w] = rmsle(y, np.maximum(bw + a * np.where(s, 0.0, adj), 0.0)) - rmsle(y, bw)
            print(
                f"  a={a:.2f} | CV7={cv7:+.6f} ({nb}/7, p16b={per['p16b']:+.5f}) | KS4={ks4:+.6f} "
                f"| TE={per['test']:+.5f} | v23m_noSCH[V1:{v23_d['val1']:+.5f} V2:{v23_d['val2']:+.5f} TE:{v23_d['test']:+.5f}]",
                flush=True,
            )

    print("\n================ STRICT OOS COMPARISON: V6b vs V7 vs V8 (4-LEARNER) ================", flush=True)
    eval_combo("REF V6b (0.36549)",        {"V6_repro": 0.5, "V3c_repro": 0.5}, (0.60,))
    eval_combo("REF V7_TRIO (0.36548)",    {"V7_LGBM": 0.50, "V7_XGB": 0.30, "V7_CatB": 0.20}, (0.65,))
    eval_combo("V8_LGBM_full",             {"V8_LGBM_full": 1.0})
    eval_combo("V8_LGBM_clean",            {"V8_LGBM_clean": 1.0})
    eval_combo("V8_XGB_clean",             {"V8_XGB_clean": 1.0})
    eval_combo("V8_CatB_clean",            {"V8_CatB_clean": 1.0})
    eval_combo("V8_Neural_clean",          {"V8_Neural_clean": 1.0})
    eval_combo("V8_QUAD (LGB+XGB+CB+NN)",  {"V8_LGBM_clean": 0.35, "V8_LGBM_full": 0.15, "V8_XGB_clean": 0.20, "V8_CatB_clean": 0.15, "V8_Neural_clean": 0.15})
    eval_combo("V8_QUAD_NO_FULL",          {"V8_LGBM_clean": 0.40, "V8_XGB_clean": 0.25, "V8_CatB_clean": 0.20, "V8_Neural_clean": 0.15})
    eval_combo("V8_QUAD + V7_TRIO + V6b",  {"V8_LGBM_clean": 0.25, "V8_XGB_clean": 0.15, "V8_CatB_clean": 0.10, "V8_Neural_clean": 0.10, "V7_LGBM": 0.15, "V7_XGB": 0.10, "V6_repro": 0.08, "V3c_repro": 0.07})
    print(f"\n[DONE V8 LAYER-2 in {(time.perf_counter()-t0)/60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
