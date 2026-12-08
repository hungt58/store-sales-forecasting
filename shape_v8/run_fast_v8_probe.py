"""Blazing-Fast End-to-End Shape-V8 Proof-of-Concept (~10 minutes total!).

1. Standalone Shape-V8 (`step=8D`, HL=450d recency weighting, 57 features):
   - `v8_lgb` (remaining checkpoints, 127 leaves, 420 rounds, ~35s/chk)
   - `v8_nn`  (Fast SwiGLU TabResNet d=64, 800 steps, bs=4096, ~20s/chk)
   - Reuses cached `v7_xgb` and `s2_orig` for tree diversity without retraining them!
2. Fast Pruned Layer-2 V8 (`V8_LGBM_clean` + `V8_XGB_clean` + `V8_Neural_clean`) across all 7 LOWO windows + Holdout `test` + `v23m` OOS (`val1/val2/test`) + `kag`.
3. Prints exact apple-to-apple OOS comparison against `V6b (0.36549)` and `V7_TRIO (0.36548)`!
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

ROOT = Path(__file__).resolve().parent.parent
V6_DIR = ROOT / "shape_v7" / "ml_tang2_v6b"
V7_OUT = ROOT / "shape_v7" / "out"
V8_OUT = ROOT / "shape_v8" / "out"
V23M_DIR = ROOT / "shape_v7" / "v23m_aligned"
V8_OUT.mkdir(parents=True, exist_ok=True)

N_THREADS = min(16, os.cpu_count() or 8)
torch.set_num_threads(N_THREADS)

sys.path.insert(0, str(ROOT / "shape_v7"))
sys.path.insert(0, str(ROOT / "shape_v8"))
from train_shape_v7_models import CHK, WINS, align_and_center, is_clean_cutoff, load_panel_tensors  # noqa: E402
from train_shape_v8_models import FEAT_NAMES, CAT_COLS, NN_CONT_IDX, GatedResBlock, _dom_bucket_arr, build_v8_cutoff_arrays  # noqa: E402
from train_layer2_v8 import (  # noqa: E402
    CAT_COLS as L2_CAT,
    DROP_RAW_LEVEL,
    HOLDOUT,
    INNER,
    KAG_STYLE,
    LABELED,
    L2ShapeMLP,
    SCH,
    extract_v8_extra_context,
    make_win_keys,
    rmsle,
    series_center,
)


class FastTabResNet64(nn.Module):
    def __init__(self, n_cont: int, d: int = 64):
        super().__init__()
        self.s_emb = nn.Embedding(54, 10)
        self.f_emb = nn.Embedding(33, 10)
        self.t_emb = nn.Embedding(5, 4)
        self.c_emb = nn.Embedding(17, 6)
        self.h_emb = nn.Embedding(16, 6)
        self.d_emb = nn.Embedding(7, 6)
        self.in_proj = nn.Linear(n_cont + 42, d)
        self.b1 = GatedResBlock(d, 0.08)
        self.b2 = GatedResBlock(d, 0.08)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.skip = nn.Linear(n_cont, 1)

    def forward(self, x_cat: torch.Tensor, x_cont: torch.Tensor) -> torch.Tensor:
        embs = torch.cat([
            self.s_emb(x_cat[:, 0]), self.f_emb(x_cat[:, 1]), self.t_emb(x_cat[:, 2]),
            self.c_emb(x_cat[:, 3]), self.h_emb(x_cat[:, 4]), self.d_emb(x_cat[:, 5]),
        ], dim=-1)
        h = self.b2(self.b1(self.in_proj(torch.cat([x_cont, embs], dim=-1))))
        return (self.head(h) + self.skip(x_cont)).squeeze(-1)


def fit_fast_nn(X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, X_ev_flat: np.ndarray, n_steps: int = 900, bs: int = 4096) -> np.ndarray:
    xc_tr = X_tr[:, NN_CONT_IDX]
    xc_ev = X_ev_flat[:, NN_CONT_IDX]
    sub = xc_tr[:: max(1, len(xc_tr) // 150000)]
    mu = np.nanmean(sub, axis=0).astype(np.float32)
    sd = np.nanstd(sub, axis=0).astype(np.float32)
    sd = np.where(sd < 1e-5, 1.0, sd)
    xc_tr_n = np.clip(np.nan_to_num((xc_tr - mu) / sd, nan=0.0), -6.0, 6.0).astype(np.float32)
    xc_ev_n = np.clip(np.nan_to_num((xc_ev - mu) / sd, nan=0.0), -6.0, 6.0).astype(np.float32)

    cat_tr = np.column_stack([
        X_tr[:, 0].astype(np.int64), X_tr[:, 1].astype(np.int64), X_tr[:, 2].astype(np.int64),
        X_tr[:, 3].astype(np.int64), np.clip(X_tr[:, 4].astype(np.int64) - 1, 0, 15), X_tr[:, 5].astype(np.int64),
    ])
    cat_ev = np.column_stack([
        X_ev_flat[:, 0].astype(np.int64), X_ev_flat[:, 1].astype(np.int64), X_ev_flat[:, 2].astype(np.int64),
        X_ev_flat[:, 3].astype(np.int64), np.clip(X_ev_flat[:, 4].astype(np.int64) - 1, 0, 15), X_ev_flat[:, 5].astype(np.int64),
    ])
    y_t = y_tr.astype(np.float32)
    w_t = w_tr.astype(np.float32)
    N = len(y_t)
    torch.manual_seed(801)
    rng = np.random.default_rng(801)
    model = FastTabResNet64(len(NN_CONT_IDX), d=64)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-3, total_steps=n_steps)
    model.train()
    for _ in range(n_steps):
        idx = rng.integers(0, N, size=bs)
        pred = model(torch.from_numpy(cat_tr[idx]), torch.from_numpy(xc_tr_n[idx]))
        wb = torch.from_numpy(w_t[idx])
        loss = ((pred - torch.from_numpy(y_t[idx])) ** 2 * wb).sum() / wb.sum().clamp_min(1e-6)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(cat_ev), torch.from_numpy(xc_ev_n)).numpy().astype(np.float64)


def run_standalone_fast(P: dict, fr: dict):
    dom_bkt = _dom_bucket_arr(P["dates"])
    need_lgb = [w for w in WINS if not (V8_OUT / f"shape_v8_lgb_{w}.npy").exists()]
    need_nn = [w for w in WINS if not (V8_OUT / f"shape_v8_nn_{w}.npy").exists()]
    if not need_lgb and not need_nn:
        print("[SKIP] v8_lgb and v8_nn already cached!", flush=True)
        return

    tb = time.perf_counter()
    dates, D = P["dates"], P["D"]
    c_max = D[pd.Timestamp("2017-08-15")] - 16
    raw_cs = [D[d] for d in pd.date_range("2014-01-08", dates[c_max], freq="8D")]
    clean_cs = [k for k in raw_cs if is_clean_cutoff(dates, k)]
    n_cut = len(clean_cs)
    nF_in = len(FEAT_NAMES)
    X_bank = np.empty((n_cut, 16, P["nS"], P["nF"], nF_in), dtype=np.float32)
    y_bank = np.empty((n_cut, 16, P["nS"], P["nF"]), dtype=np.float32)
    ok_bank = np.empty((n_cut, 16, P["nS"], P["nF"]), dtype=bool)
    cut_arr = np.array(clean_cs, dtype=np.int32)
    for i, k in enumerate(clean_cs):
        X_bank[i], y_bank[i], ok_bank[i] = build_v8_cutoff_arrays(P, dom_bkt, k, with_y=True)
    X_evals = {w: build_v8_cutoff_arrays(P, dom_bkt, D[pd.Timestamp(CHK[w])], with_y=False)[0] for w in WINS}
    print(f"[BANK-FAST] {n_cut} step=8D cutoffs ready in {time.perf_counter()-tb:.1f}s ({X_bank.nbytes/1e9:.2f} GB)", flush=True)

    def get_slice(w: str):
        c_win = D[pd.Timestamp(CHK[w])]
        sel = np.where(cut_arr <= c_win - 16)[0]
        ages = (c_win - cut_arr[sel]).astype(np.float32)
        w_cut = (0.5 ** (ages / 450.0)).astype(np.float32); w_cut /= w_cut.mean()
        ok_s = ok_bank[sel]
        X_tr = X_bank[sel][ok_s]
        y_tr = y_bank[sel][ok_s]
        w_tr = np.repeat(w_cut, ok_s.reshape(len(sel), -1).sum(axis=1))
        return c_win, X_tr, y_tr, w_tr

    if need_lgb:
        print("\n=== Fast Standalone 1/2: ShapeV8-LGBM (HL=450d, 57 feats, 420 rounds) ===", flush=True)
        for w in need_lgb:
            tw = time.perf_counter()
            c_win, X_tr, y_tr, w_tr = get_slice(w)
            prm = dict(
                objective="l2", learning_rate=0.065, num_leaves=127, min_data_in_leaf=500,
                feature_fraction=0.60, bagging_fraction=0.75, bagging_freq=5, lambda_l2=20.0,
                verbose=-1, num_threads=N_THREADS, seed=811, max_bin=127,
            )
            ds = lgb.Dataset(X_tr, y_tr, weight=w_tr, feature_name=FEAT_NAMES, categorical_feature=CAT_COLS, free_raw_data=True)
            mdl = lgb.train(prm, ds, num_boost_round=420)
            pred = mdl.predict(X_evals[w].reshape(-1, nF_in))
            if w == "kag":
                imp = pd.Series(mdl.feature_importance("gain"), index=FEAT_NAMES).sort_values(ascending=False)
                print("  [Top 12 gain]:", (imp / imp.sum()).round(3).head(12).to_dict(), flush=True)
            f_win = fr[w][0].reset_index(drop=True)
            s = align_and_center(pred.reshape(16, P["nS"], P["nF"]), P, c_win, f_win)
            np.save(V8_OUT / f"shape_v8_lgb_{w}.npy", s)
            msg = ""
            if w != "kag":
                m = f_win["clean"].to_numpy()
                yc = f_win["ly"].to_numpy() - f_win.groupby(["store_nbr", "family"])["ly"].transform("mean").to_numpy()
                s7 = np.load(V7_OUT / f"shape_v7_lgb_{w}.npy")
                msg = f" | RMSE={np.sqrt(np.mean((yc[m]-s[m])**2)):.5f} (vs v7_lgb={np.sqrt(np.mean((yc[m]-s7[m])**2)):.5f})"
            print(f"  [v8_lgb] {w:5s} ({time.perf_counter()-tw:.1f}s){msg}", flush=True)
            del X_tr, y_tr, w_tr, ds, mdl
            gc.collect()

    if need_nn:
        print("\n=== Fast Standalone 2/2: ShapeV8-TabResNet64 (PyTorch SwiGLU, HL=450d, 900 steps) ===", flush=True)
        for w in need_nn:
            tw = time.perf_counter()
            c_win, X_tr, y_tr, w_tr = get_slice(w)
            pred = fit_fast_nn(X_tr, y_tr, w_tr, X_evals[w].reshape(-1, nF_in), n_steps=900, bs=4096)
            f_win = fr[w][0].reset_index(drop=True)
            s = align_and_center(pred.reshape(16, P["nS"], P["nF"]), P, c_win, f_win)
            np.save(V8_OUT / f"shape_v8_nn_{w}.npy", s)
            msg = ""
            if w != "kag":
                m = f_win["clean"].to_numpy()
                yc = f_win["ly"].to_numpy() - f_win.groupby(["store_nbr", "family"])["ly"].transform("mean").to_numpy()
                s7n = np.load(V7_OUT / f"shape_v7_nn_{w}.npy")
                s8l = np.load(V8_OUT / f"shape_v8_lgb_{w}.npy")
                s7x = np.load(V7_OUT / f"shape_v7_xgb_{w}.npy")
                ens = 0.45 * s8l + 0.30 * s7x + 0.25 * s
                msg = f" | nn={np.sqrt(np.mean((yc[m]-s[m])**2)):.5f} (vs old ShapeNet2D={np.sqrt(np.mean((yc[m]-s7n[m])**2)):.5f}) | ENS={np.sqrt(np.mean((yc[m]-ens[m])**2)):.5f}"
            print(f"  [v8_nn ] {w:5s} ({time.perf_counter()-tw:.1f}s){msg}", flush=True)
            del X_tr, y_tr, w_tr
            gc.collect()


def build_fast_l2_X(fr: dict, B: list[str], extra_ctx: dict, v23m: dict):
    k = fr["kag"][0]
    FAM = {v: i for i, v in enumerate(sorted(k["family"].unique()))}
    CITY = {v: i for i, v in enumerate(sorted(k["city"].unique()))}
    TYPE = {v: i for i, v in enumerate(sorted(k["type"].unique()))}
    TR = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["date"], usecols=["date", "store_nbr", "family", "sales"])
    TR["l"] = np.log1p(TR["sales"]); TR["dow"] = TR["date"].dt.dayofweek
    TX = pd.read_csv(ROOT / "data" / "transactions.csv", parse_dates=["date"])
    TX["lt"] = np.log1p(TX["transactions"]); TX["dow"] = TX["date"].dt.dayofweek

    sh = {
        "v8_lgb": {w: np.load(V8_OUT / f"shape_v8_lgb_{w}.npy") for w in LABELED + ["kag"]},
        "v8_nn":  {w: np.load(V8_OUT / f"shape_v8_nn_{w}.npy") for w in LABELED + ["kag"]},
        "v7_lgb": {w: np.load(V7_OUT / f"shape_v7_lgb_{w}.npy") for w in LABELED + ["kag"]},
        "v7_xgb": {w: np.load(V7_OUT / f"shape_v7_xgb_{w}.npy") for w in LABELED + ["kag"]},
        "s2orig": {w: np.load(V7_OUT / f"shape_s2orig_{w}.npy") for w in LABELED + ["kag"]},
    }
    hs_cache = {}
    def get_hs(w, f):
        if w in hs_cache: return hs_cache[w]
        c = f["date"].min() - pd.Timedelta(days=1)
        g = TR[(TR["date"] > c - pd.Timedelta(days=56)) & (TR["date"] <= c)]
        dow = f["date"].dt.dayofweek.to_numpy()
        s8 = g.groupby(["store_nbr", "family", "dow"])["l"].mean() - g.groupby(["store_nbr", "family"])["l"].mean()
        fm = g.groupby(["family", "dow"])["l"].mean() - g.groupby("family")["l"].mean()
        t = TX[(TX["date"] > c - pd.Timedelta(days=56)) & (TX["date"] <= c)]
        tm = t.groupby(["store_nbr", "dow"])["lt"].mean() - t.groupby("store_nbr")["lt"].mean()
        l2 = TR[["date", "store_nbr", "family", "l"]].copy(); l2["date"] = l2["date"] + pd.Timedelta(days=728)
        v = f[["date", "store_nbr", "family"]].merge(l2, on=["date", "store_nbr", "family"], how="left")["l"].fillna(0).to_numpy()
        out = pd.DataFrame({
            "dow8_ser": pd.Series(list(zip(f["store_nbr"], f["family"], dow))).map(s8).fillna(0).to_numpy(dtype=np.float32),
            "dow8_fam": pd.Series(list(zip(f["family"], dow))).map(fm).fillna(0).to_numpy(dtype=np.float32),
            "dow8_txn": pd.Series(list(zip(f["store_nbr"], dow))).map(tm).fillna(0).to_numpy(dtype=np.float32),
            "ly728_c": (v - pd.Series(v).groupby([f["store_nbr"].to_numpy(), f["family"].to_numpy()]).transform("mean").to_numpy()).astype(np.float32),
        }, index=f.index)
        hs_cache[w] = out
        return out

    def one(w, pb_ovr=None):
        f, M = fr[w]; f = f.reset_index(drop=True)
        pb = np.maximum(pb_ovr if pb_ovr is not None else f["pb"].to_numpy(), 0.0)
        key = [f["store_nbr"].to_numpy(), f["family"].to_numpy()]
        cen = lambda v: v - pd.Series(v).groupby(key).transform("mean").to_numpy()
        pb_c = cen(pb)
        promo = np.log1p(f["onpromotion"].to_numpy())
        promo28 = np.log1p(f["promo28"].to_numpy())
        sp = f.groupby(["store_nbr", "family"])["onpromotion"].transform("mean").to_numpy()
        neu_gbd = f["neu"].to_numpy() - f["gbd"].to_numpy()
        dim = f["date"].dt.days_in_month.to_numpy(); to_eom = dim - f["dom"].to_numpy()
        cols = {
            "fam": f["family"].map(FAM).to_numpy(dtype=np.int32),
            "store": f["store_nbr"].to_numpy(dtype=np.int32),
            "city": f["city"].map(CITY).to_numpy(dtype=np.int32),
            "stype": f["type"].map(TYPE).to_numpy(dtype=np.int32),
            "cluster": f["cluster"].to_numpy(dtype=np.int32),
            "h": f["h"].to_numpy(dtype=np.float32),
            "dow": f["dow"].to_numpy(dtype=np.float32),
            "hol_nat": f["hol_nat"].to_numpy(dtype=np.float32),
            "hol_loc": f["hol_loc"].to_numpy(dtype=np.float32),
            "m7_m28": (f["m7"].to_numpy() - f["m28"].to_numpy()).astype(np.float32),
            "m28_m56": (f["m28"].to_numpy() - f["m56"].to_numpy()).astype(np.float32),
            "zero56": f["zero56"].to_numpy(dtype=np.float32),
            "txn28": f["txn28"].to_numpy(dtype=np.float32),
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
        for i in range(len(B)):
            cols[f"dc_{i}"] = cen(M[i] - pb).astype(np.float32)
        s8l, s8n, s7l, s7x, s2 = sh["v8_lgb"][w], sh["v8_nn"][w], sh["v7_lgb"][w], sh["v7_xgb"][w], sh["s2orig"][w]
        s_ens = 0.40 * s8l + 0.25 * s7x + 0.20 * s8n + 0.15 * s7l
        cols.update({
            "sh8_lgb": s8l.astype(np.float32), "sh8_nn": s8n.astype(np.float32),
            "sh7_lgb": s7l.astype(np.float32), "sh7_xgb": s7x.astype(np.float32), "sh2_o": s2.astype(np.float32),
            "sh_ens": s_ens.astype(np.float32),
            "shx8_lgb": (s8l - pb_c).astype(np.float32), "shx8_nn": (s8n - pb_c).astype(np.float32),
            "shx7_xgb": (s7x - pb_c).astype(np.float32), "shx_ens": (s_ens - pb_c).astype(np.float32),
            "sh_disp": np.std(np.vstack([s8l, s7x, s8n]), axis=0).astype(np.float32),
            "sh_nn_tree": (s8n - 0.5 * (s8l + s7x)).astype(np.float32),
            "sh_rec_unif": (s8l - s7l).astype(np.float32),
        })
        return pd.concat([pd.DataFrame(cols, index=f.index), get_hs(w, f), extra_ctx[w]], axis=1)

    X_pb = {w: one(w) for w in LABELED + ["kag"]}
    X_v23 = {w: one(w, v23m[w]) for w in ("val1", "val2", "test", "kag")}
    return X_pb, X_v23


def run_fast_l2(P: dict, fr: dict, B: list[str], v23m: dict):
    extra_ctx = extract_v8_extra_context(P, fr)
    X_pb, X_v23 = build_fast_l2_X(fr, B, extra_ctx, v23m)
    print(f"\n[FAST-L2] Pure centered V8 features ready: {X_pb['kag'].shape[1]} cols", flush=True)

    y_d, pb_d, m_d, k_d = {}, {}, {}, {}
    for w in LABELED + ["kag"]:
        f = fr[w][0].reset_index(drop=True)
        k_d[w] = make_win_keys(f, w); pb_d[w] = np.maximum(f["pb"].to_numpy(), 0.0); m_d[w] = f["clean"].to_numpy()
        if w != "kag": y_d[w] = f["ly"].to_numpy()

    cols = list(X_pb["kag"].columns)
    cont_cols = [c for c in cols if c not in L2_CAT]
    ftypes = ["c" if c in L2_CAT else "q" for c in cols]

    def fit_lgb(tr_ws, ev_list):
        X_tr = pd.concat([X_pb[w][m_d[w]] for w in tr_ws], ignore_index=True)
        r = np.clip(series_center(np.concatenate([(y_d[w] - pb_d[w])[m_d[w]] for w in tr_ws]), np.concatenate([k_d[w][m_d[w]] for w in tr_ws])), -3.0, 3.0)
        cfgs = [
            dict(leaves=31, mdl=1200, ff=0.45, l2=30.0, rounds=340, lr=0.035),
            dict(leaves=43, mdl=2200, ff=0.55, l2=15.0, rounds=380, lr=0.035),
            dict(leaves=23, mdl=1500, ff=0.50, l2=45.0, rounds=340, lr=0.035),
        ]
        acc = {tag: np.zeros(len(Xe), dtype=np.float64) for tag, Xe, _ in ev_list}
        for i, cfg in enumerate(cfgs):
            p = dict(objective="l2", learning_rate=cfg["lr"], num_leaves=cfg["leaves"], min_data_in_leaf=cfg["mdl"],
                     feature_fraction=cfg["ff"], bagging_fraction=0.8, bagging_freq=1, lambda_l2=cfg["l2"],
                     max_cat_to_onehot=8, cat_smooth=50, verbose=-1, num_threads=N_THREADS, seed=800 + i)
            mdl = lgb.train(p, lgb.Dataset(X_tr[cols], r, categorical_feature=L2_CAT, free_raw_data=True), num_boost_round=cfg["rounds"])
            for tag, Xe, ke in ev_list:
                acc[tag] += series_center(mdl.predict(Xe[cols]), ke) / len(cfgs)
        return acc

    def fit_xgb(tr_ws, ev_list):
        X_tr = pd.concat([X_pb[w][m_d[w]] for w in tr_ws], ignore_index=True)
        r = np.clip(series_center(np.concatenate([(y_d[w] - pb_d[w])[m_d[w]] for w in tr_ws]), np.concatenate([k_d[w][m_d[w]] for w in tr_ws])), -3.0, 3.0).astype(np.float32)
        dtr = xgb.DMatrix(X_tr[cols].to_numpy(dtype=np.float32), label=r, feature_names=cols, feature_types=ftypes, enable_categorical=True)
        prm = dict(objective="reg:squarederror", tree_method="hist", max_depth=5, learning_rate=0.035,
                   min_child_weight=1000, subsample=0.75, colsample_bytree=0.50, reg_lambda=50.0,
                   max_bin=128, max_cat_to_onehot=8, nthread=N_THREADS, seed=821)
        bst = xgb.train(prm, dtr, num_boost_round=340)
        out = {}
        for tag, Xe, ke in ev_list:
            dev = xgb.DMatrix(Xe[cols].to_numpy(dtype=np.float32), feature_names=cols, feature_types=ftypes, enable_categorical=True)
            out[tag] = series_center(bst.predict(dev), ke)
        return out

    def fit_nn(tr_ws, ev_list):
        X_tr = pd.concat([X_pb[w][m_d[w]] for w in tr_ws], ignore_index=True)
        r = np.clip(series_center(np.concatenate([(y_d[w] - pb_d[w])[m_d[w]] for w in tr_ws]), np.concatenate([k_d[w][m_d[w]] for w in tr_ws])), -3.0, 3.0).astype(np.float32)
        xr = X_tr[cont_cols].to_numpy(dtype=np.float32)
        mu = np.nanmean(xr, axis=0).astype(np.float32); sd = np.nanstd(xr, axis=0).astype(np.float32); sd = np.where(sd < 1e-5, 1.0, sd)
        xn = np.clip(np.nan_to_num((xr - mu) / sd, nan=0.0), -6.0, 6.0)
        cat_tr = X_tr[L2_CAT].to_numpy(dtype=np.int64)
        ev_t = {
            tag: (torch.from_numpy(Xe[L2_CAT].to_numpy(dtype=np.int64)),
                  torch.from_numpy(np.clip(np.nan_to_num((Xe[cont_cols].to_numpy(dtype=np.float32) - mu) / sd, nan=0.0), -6.0, 6.0)), ke)
            for tag, Xe, ke in ev_list
        }
        acc = {tag: np.zeros(len(Xe), dtype=np.float64) for tag, Xe, _ in ev_list}
        N, bs, epochs = len(r), 4096, 12
        for seed in (851, 852):
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            mdl = L2ShapeMLP(len(cont_cols), d=128)
            opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-3, weight_decay=3e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((N + bs - 1) // bs))
            mdl.train()
            for _ in range(epochs):
                perm = rng.permutation(N)
                for i in range(0, N, bs):
                    idx = perm[i : i + bs]
                    loss = ((mdl(torch.from_numpy(cat_tr[idx]), torch.from_numpy(xn[idx])) - torch.from_numpy(r[idx])) ** 2).mean()
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0); opt.step(); sched.step()
            mdl.eval()
            with torch.no_grad():
                for tag, (ce, xe, ke) in ev_t.items():
                    acc[tag] += series_center(mdl(ce, xe).numpy(), ke) / 2.0
        return acc

    packs = {}
    for name, fn in [("V8f_LGBM", fit_lgb), ("V8f_XGB", fit_xgb), ("V8f_NN", fit_nn)]:
        tj = time.perf_counter()
        res_pb, res_v23 = {}, {}
        for w in INNER:
            tr = [x for x in INNER if x != w]
            ev = [(f"pb_{w}", X_pb[w], k_d[w])] + ([(f"v23_{w}", X_v23[w], k_d[w])] if w in ("val1", "val2") else [])
            p = fn(tr, ev)
            res_pb[w] = p[f"pb_{w}"]
            if w in ("val1", "val2"): res_v23[w] = p[f"v23_{w}"]
        pte = fn(INNER, [("pb_test", X_pb[HOLDOUT], k_d[HOLDOUT]), ("v23_test", X_v23[HOLDOUT], k_d[HOLDOUT])])
        res_pb[HOLDOUT], res_v23[HOLDOUT] = pte["pb_test"], pte["v23_test"]
        pk = fn(LABELED, [("pb_kag", X_pb["kag"], k_d["kag"]), ("v23_kag", X_v23["kag"], k_d["kag"])])
        packs[name] = dict(pb=res_pb, v23=res_v23, kag_pb=pk["pb_kag"], kag_v23=pk["v23_kag"])
        pickle.dump(packs[name], open(V8_OUT / f"l2_pack_{name}.pkl", "wb"))
        print(f"  [{name}] done in {time.perf_counter()-tj:.1f}s", flush=True)

    for m in ("V3c_repro", "V6_repro", "V7_LGBM", "V7_XGB", "V7_CatB"):
        packs[m] = pickle.load(open(V7_OUT / f"l2_pack_{m}.pkl", "rb"))

    print("\n================ FAST SHAPE-V8 STRICT OOS RESULTS VS V6b & V7 ================", flush=True)
    def show(label, wts, alphas=(0.60, 0.65, 0.70)):
        for a in alphas:
            per = {}
            for w in LABELED:
                f = fr[w][0].reset_index(drop=True); m = f["clean"].to_numpy(); y = f["ly"].to_numpy(); pb = np.maximum(f["pb"].to_numpy(), 0.0)
                adj = sum(wt * packs[k]["pb"][w] for k, wt in wts.items())
                per[w] = rmsle(y[m], np.maximum(pb + a * adj, 0.0)[m]) - rmsle(y[m], pb[m])
            v23_d = {}
            for w in ("val1", "val2", "test"):
                f = fr[w][0].reset_index(drop=True); y = f["ly"].to_numpy(); bw = np.maximum(v23m[w], 0.0); s = (f["family"] == SCH).to_numpy()
                adj = sum(wt * packs[k]["v23"][w] for k, wt in wts.items())
                v23_d[w] = rmsle(y, np.maximum(bw + a * np.where(s, 0.0, adj), 0.0)) - rmsle(y, bw)
            cv7 = np.mean([per[w] for w in INNER]); ks4 = np.mean([per[w] for w in KAG_STYLE]); nb = sum(per[w] < 0 for w in INNER)
            print(f"  {label:24s} a={a:.2f} | CV7={cv7:+.6f} ({nb}/7, p16b={per['p16b']:+.5f}) KS4={ks4:+.6f} TE={per['test']:+.5f} | v23m[V1:{v23_d['val1']:+.5f} V2:{v23_d['val2']:+.5f} TE:{v23_d['test']:+.5f}]", flush=True)

    show("REF V6b (0.36549)",       {"V6_repro": 0.5, "V3c_repro": 0.5}, (0.60,))
    show("REF V7_TRIO (0.36548)",   {"V7_LGBM": 0.5, "V7_XGB": 0.3, "V7_CatB": 0.2}, (0.65,))
    show("V8f_LGBM",                {"V8f_LGBM": 1.0}, (0.60, 0.65))
    show("V8f_XGB",                 {"V8f_XGB": 1.0}, (0.60, 0.65))
    show("V8f_NN (PyTorch L2!)",    {"V8f_NN": 1.0}, (0.50, 0.60))
    show("V8f_TRIO (LGB+XGB+NN)",   {"V8f_LGBM": 0.50, "V8f_XGB": 0.30, "V8f_NN": 0.20}, (0.65, 0.70))
    show("V8f + V7_CatB + V6b",     {"V8f_LGBM": 0.35, "V8f_XGB": 0.20, "V8f_NN": 0.15, "V7_CatB": 0.15, "V6_repro": 0.08, "V3c_repro": 0.07}, (0.65, 0.70))


def main():
    t0 = time.perf_counter()
    z = pickle.load(open(V6_DIR / "pp" / "ml" / "frames_ml.pkl", "rb"))
    fr, B = z["frames"], z["B"]
    v23m = {w: np.load(V23M_DIR / f"v23m_{w}.npy") for w in ("val1", "val2", "test", "kag")}
    P = load_panel_tensors()
    run_standalone_fast(P, fr)
    run_fast_l2(P, fr, B, v23m)
    print(f"\n[FAST SHAPE-V8 PROBE DONE in {(time.perf_counter()-t0)/60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
