"""Train 3 Orthogonal Anti-Overfit Layer-2 Shape-V8 Learners:
  1. `V8f_CatB`         : Oblivious-Tree CatBoost on pure centered V8 features (closes the missing CatBoost pillar in Shape-V8!)
  2. `V8f_ET_LGBM`      : Ultra-regularized Extra-Trees shallow LightGBM (directly combats sparse-family tree variance!)
  3. `V8f_Ridge_PerFam` : Hierarchical Global + Per-Family Ridge Regression (5th orthogonal linear paradigm, zero tree/neural variance!)

Evaluates strictly on 7-window LOWO CV + KS4 + p16b (Aug 2016 BTS) + Holdout `test` + `v23m` OOS (`val1/val2/test`).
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
from catboost import CatBoostRegressor, Pool
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
V6_DIR = ROOT / "shape_v7" / "ml_tang2_v6b"
V7_OUT = ROOT / "shape_v7" / "out"
V8_OUT = ROOT / "shape_v8" / "out"
V23M_DIR = ROOT / "shape_v7" / "v23m_aligned"
N_THREADS = min(16, os.cpu_count() or 8)

sys.path.insert(0, str(ROOT / "shape_v7"))
sys.path.insert(0, str(ROOT / "shape_v8"))
from train_shape_v7_models import load_panel_tensors  # noqa: E402
from train_layer2_v8 import (  # noqa: E402
    CAT_COLS as L2_CAT,
    HOLDOUT,
    INNER,
    KAG_STYLE,
    LABELED,
    SCH,
    extract_v8_extra_context,
    make_win_keys,
    rmsle,
    series_center,
)
from run_fast_v8_probe import build_fast_l2_X  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    z = pickle.load(open(V6_DIR / "pp" / "ml" / "frames_ml.pkl", "rb"))
    fr, B = z["frames"], z["B"]
    v23m = {w: np.load(V23M_DIR / f"v23m_{w}.npy") for w in ("val1", "val2", "test", "kag")}

    P = load_panel_tensors()
    extra_ctx = extract_v8_extra_context(P, fr)
    del P
    gc.collect()

    X_pb, X_v23 = build_fast_l2_X(fr, B, extra_ctx, v23m)
    cols = list(X_pb["kag"].columns)
    cont_cols = [c for c in cols if c not in L2_CAT]
    cat_idx = [cols.index(c) for c in L2_CAT]
    print(f"[V8-UPGRADE] Pure centered V8 features ready: {len(cols)} cols ({len(cont_cols)} cont, {len(L2_CAT)} cat)", flush=True)

    y_d, pb_d, m_d, k_d = {}, {}, {}, {}
    for w in LABELED + ["kag"]:
        f = fr[w][0].reset_index(drop=True)
        k_d[w] = make_win_keys(f, w)
        pb_d[w] = np.maximum(f["pb"].to_numpy(), 0.0)
        m_d[w] = f["clean"].to_numpy()
        if w != "kag":
            y_d[w] = f["ly"].to_numpy()

    def get_tr_target(tr_ws):
        X_tr = pd.concat([X_pb[w][m_d[w]] for w in tr_ws], ignore_index=True)
        r = np.clip(
            series_center(
                np.concatenate([(y_d[w] - pb_d[w])[m_d[w]] for w in tr_ws]),
                np.concatenate([k_d[w][m_d[w]] for w in tr_ws]),
            ),
            -3.0,
            3.0,
        )
        return X_tr, r

    # 1. V8f_CatB: Oblivious-Tree CatBoost (2-seed bagged, strong L2)
    def fit_catb(tr_ws, ev_list):
        X_tr, r = get_tr_target(tr_ws)
        X_tr_cb = X_tr[cols].copy()
        for c in L2_CAT:
            X_tr_cb[c] = X_tr_cb[c].astype(np.int32)
        tr_pool = Pool(X_tr_cb, r, cat_features=cat_idx)
        ev_pools = {}
        for tag, Xe, _ in ev_list:
            Xe_cb = Xe[cols].copy()
            for c in L2_CAT:
                Xe_cb[c] = Xe_cb[c].astype(np.int32)
            ev_pools[tag] = Pool(Xe_cb, cat_features=cat_idx)

        acc = {tag: np.zeros(len(Xe), dtype=np.float64) for tag, Xe, _ in ev_list}
        seeds = (841, 842)
        for sd in seeds:
            mdl = CatBoostRegressor(
                loss_function="RMSE",
                iterations=580,
                learning_rate=0.045,
                depth=6,
                l2_leaf_reg=25.0,
                random_strength=2.0,
                subsample=0.80,
                rsm=0.55,
                random_seed=sd,
                thread_count=N_THREADS,
                verbose=False,
            )
            mdl.fit(tr_pool)
            for tag, _, ke in ev_list:
                acc[tag] += series_center(mdl.predict(ev_pools[tag]), ke) / len(seeds)
        return acc

    # 2. V8f_ET_LGBM: Anti-Overfit Extra-Trees Shallow LightGBM (3-seed)
    def fit_et_lgb(tr_ws, ev_list):
        X_tr, r = get_tr_target(tr_ws)
        cfgs = [
            dict(leaves=19, mdl=2500, ff=0.40, l2=60.0, l1=5.0, rounds=420, lr=0.032),
            dict(leaves=25, mdl=2000, ff=0.45, l2=45.0, l1=3.0, rounds=400, lr=0.032),
            dict(leaves=15, mdl=3000, ff=0.38, l2=80.0, l1=8.0, rounds=450, lr=0.030),
        ]
        acc = {tag: np.zeros(len(Xe), dtype=np.float64) for tag, Xe, _ in ev_list}
        for i, cfg in enumerate(cfgs):
            p = dict(
                objective="l2",
                learning_rate=cfg["lr"],
                num_leaves=cfg["leaves"],
                min_data_in_leaf=cfg["mdl"],
                feature_fraction=cfg["ff"],
                bagging_fraction=0.75,
                bagging_freq=1,
                lambda_l2=cfg["l2"],
                lambda_l1=cfg["l1"],
                extra_trees=True,
                max_cat_to_onehot=8,
                cat_smooth=80,
                verbose=-1,
                num_threads=N_THREADS,
                seed=860 + i,
            )
            mdl = lgb.train(
                p,
                lgb.Dataset(X_tr[cols], r, categorical_feature=L2_CAT, free_raw_data=True),
                num_boost_round=cfg["rounds"],
            )
            for tag, Xe, ke in ev_list:
                acc[tag] += series_center(mdl.predict(Xe[cols]), ke) / len(cfgs)
        return acc

    # 3. V8f_Ridge_PerFam: Hierarchical Global + Per-Family Shrunken Ridge Regression
    def fit_ridge_perfam(tr_ws, ev_list):
        X_tr, r = get_tr_target(tr_ws)
        x_raw = X_tr[cont_cols].to_numpy(dtype=np.float64)
        mu = np.nanmean(x_raw, axis=0)
        sd = np.nanstd(x_raw, axis=0)
        sd = np.where(sd < 1e-5, 1.0, sd)
        x_n = np.clip(np.nan_to_num((x_raw - mu) / sd, nan=0.0), -6.0, 6.0)
        fam_tr = X_tr["fam"].to_numpy(dtype=np.int32)

        # Global ridge
        g_mod = Ridge(alpha=5000.0, fit_intercept=False)
        g_mod.fit(x_n, r)
        g_pred_tr = g_mod.predict(x_n)
        res_tr = r - g_pred_tr

        # Per-family residual ridge (heavily shrunken toward global!)
        fam_mods = {}
        for fi in np.unique(fam_tr):
            mf = fam_tr == fi
            fm = Ridge(alpha=4000.0, fit_intercept=False)
            fm.fit(x_n[mf], res_tr[mf])
            fam_mods[int(fi)] = fm

        out = {}
        for tag, Xe, ke in ev_list:
            xe_raw = Xe[cont_cols].to_numpy(dtype=np.float64)
            xe_n = np.clip(np.nan_to_num((xe_raw - mu) / sd, nan=0.0), -6.0, 6.0)
            p = g_mod.predict(xe_n)
            fam_ev = Xe["fam"].to_numpy(dtype=np.int32)
            for fi, fm in fam_mods.items():
                mf = fam_ev == fi
                if mf.any():
                    p[mf] += fm.predict(xe_n[mf])
            out[tag] = series_center(p, ke)
        return out

    jobs = [
        ("V8f_Ridge_PerFam", fit_ridge_perfam),
        ("V8f_ET_LGBM", fit_et_lgb),
        ("V8f_CatB", fit_catb),
    ]

    packs = {}
    for name, fn in jobs:
        fp = V8_OUT / f"l2_pack_{name}.pkl"
        if fp.exists():
            packs[name] = pickle.load(open(fp, "rb"))
            print(f"[SKIP] Loaded cached {name}", flush=True)
            continue
        tj = time.perf_counter()
        print(f"\n[TRAIN] Strict 7-window LOWO + Holdout + KAG for {name}...", flush=True)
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

    # Load existing V8 + V7 packs for strict apple-to-apple audit
    for m in ("V8f_LGBM", "V8f_XGB", "V8f_NN"):
        packs[m] = pickle.load(open(V8_OUT / f"l2_pack_{m}.pkl", "rb"))
    for m in ("V7_LGBM", "V7_XGB", "V7_CatB", "V6_repro", "V3c_repro"):
        packs[m] = pickle.load(open(V7_OUT / f"l2_pack_{m}.pkl", "rb"))

    def eval_combo(label: str, wts: dict[str, float], alphas=(0.65, 0.70, 0.75)):
        print(f"\n--- {label} ---", flush=True)
        for a in alphas:
            per = {}
            for w in LABELED:
                f = fr[w][0].reset_index(drop=True)
                m = f["clean"].to_numpy()
                y = f["ly"].to_numpy()
                pb = np.maximum(f["pb"].to_numpy(), 0.0)
                adj = sum(wt * packs[k]["pb"][w] for k, wt in wts.items())
                per[w] = rmsle(y[m], np.maximum(pb + a * adj, 0.0)[m]) - rmsle(y[m], pb[m])
            cv7 = np.mean([per[w] for w in INNER])
            ks4 = np.mean([per[w] for w in KAG_STYLE])
            nb = sum(per[w] < 0 for w in INNER)
            v23_d = {}
            for w in ("val1", "val2", "test"):
                f = fr[w][0].reset_index(drop=True)
                y = f["ly"].to_numpy()
                bw = np.maximum(v23m[w], 0.0)
                s = (f["family"] == SCH).to_numpy()
                adj = sum(wt * packs[k]["v23"][w] for k, wt in wts.items())
                v23_d[w] = rmsle(y, np.maximum(bw + a * np.where(s, 0.0, adj), 0.0)) - rmsle(y, bw)
            # Also check p16b SCHOOL!
            f16 = fr["p16b"][0].reset_index(drop=True)
            s16 = (f16["family"] == SCH).to_numpy()
            pb16 = np.maximum(f16["pb"].to_numpy(), 0.0)
            adj16 = sum(wt * packs[k]["pb"]["p16b"] for k, wt in wts.items())
            sch16 = rmsle(f16["ly"].to_numpy()[s16], np.maximum(pb16 + a * adj16, 0.0)[s16]) - rmsle(f16["ly"].to_numpy()[s16], pb16[s16])
            print(
                f"  a={a:.2f} | CV7={cv7:+.6f} ({nb}/7, p16b={per['p16b']:+.5f}, sch16={sch16:+.5f}) | KS4={ks4:+.6f} "
                f"| TE={per['test']:+.5f} | v23m[V1:{v23_d['val1']:+.5f} V2:{v23_d['val2']:+.5f} TE:{v23_d['test']:+.5f}]",
                flush=True,
            )

    print("\n================ STRICT OOS AUDIT: SHAPE-V8 vs UPGRADED SHAPE-V8.5 (6-ARCH) ================", flush=True)
    eval_combo("REF V8_GRAND (old)", {"V8f_LGBM": 0.35, "V8f_XGB": 0.20, "V8f_NN": 0.15, "V7_CatB": 0.15, "V6_repro": 0.08, "V3c_repro": 0.07}, (0.70,))
    eval_combo("NEW V8f_CatB (solo)", {"V8f_CatB": 1.0}, (0.70,))
    eval_combo("NEW V8f_ET_LGBM (solo)", {"V8f_ET_LGBM": 1.0}, (0.70,))
    eval_combo("NEW V8f_Ridge_PerFam (solo)", {"V8f_Ridge_PerFam": 1.0}, (0.70,))
    eval_combo("V8.5_PURE5 (LGB+XGB+CB+ET+NN)", {"V8f_LGBM": 0.25, "V8f_XGB": 0.20, "V8f_CatB": 0.20, "V8f_ET_LGBM": 0.20, "V8f_NN": 0.15})
    eval_combo("V8.5_PURE6 (+Ridge_PerFam)", {"V8f_LGBM": 0.20, "V8f_XGB": 0.18, "V8f_CatB": 0.18, "V8f_ET_LGBM": 0.18, "V8f_NN": 0.14, "V8f_Ridge_PerFam": 0.12})
    eval_combo("V8.5_GRAND (+V7_CatB+V6b)", {"V8f_LGBM": 0.18, "V8f_XGB": 0.15, "V8f_CatB": 0.16, "V8f_ET_LGBM": 0.16, "V8f_NN": 0.12, "V8f_Ridge_PerFam": 0.10, "V7_CatB": 0.06, "V6_repro": 0.04, "V3c_repro": 0.03})
    print(f"\n[DONE V8.5 LAYER-2 UPGRADE in {(time.perf_counter()-t0)/60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
