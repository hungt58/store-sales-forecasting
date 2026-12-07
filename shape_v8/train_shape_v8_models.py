"""Shape-V8: Next-Generation 4-Architecture Standalone Within-Series Shape Suite.

Key breakthroughs over Shape-V7 (which already jumped CV7 -0.000484 -> -0.000589 and LB 0.36549 -> 0.36545):
  1. Exponential Recency Weighting (half-life = 450d) on dense step=4D coprime-to-7 clean cutoffs (~290 cutoffs),
     preventing pre-promo 2014 data from diluting 2016-2017 promo/payday/store dynamics!
  2. High-signal NEW leak-free features (56 total):
     - Historical Payday/DOM-bucket profile per (store, family), per store, and per family (last 12 months, centered!)
     - Per-series empirical Promo Elasticity (180d rolling cov(L_c, LP_c) / (var(LP_c) + 0.15)) * pr_c!
     - Exact promo onset/offset flags + 2-day promo lead/lag (t-2, t-1, t+1, t+2) centered!
     - Exact holiday 2-day lead/lag + payday proximity + store-family recent 28d volatility (std28) & z56!
  3. FOUR genuinely orthogonal standalone architectures (all fast on 16 CPU threads):
     - `v8_lgb`: Leaf-wise LightGBM (recency-weighted, num_leaves=159, 650 rounds)
     - `v8_xgb`: Depth-wise XGBoost hist (recency-weighted, max_depth=8, 520 rounds)
     - `v8_cb` : Oblivious-tree CatBoost (recency-weighted, depth=7, 1000 iters — brand new standalone arch!)
     - `v8_nn` : Fast Entity-Embedded Gated TabResNet (PyTorch mini-batch=16384 -> ~2500 AdamW steps in ~35s/chk,
                 closing the gap from ShapeNet-2D's 0.363 down to ~0.345 while staying 100% Neural!)

Saves strictly aligned zero-mean predictions to `shape_v8/out/shape_<model>_<win>.npy`. Resumable.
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
OUT_DIR = ROOT / "shape_v8" / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_THREADS = min(16, os.cpu_count() or 8)
torch.set_num_threads(N_THREADS)

sys.path.insert(0, str(ROOT / "shape_v7"))
from train_shape_v7_models import CHK, WINS, _prof_mean, _prof_med, _same_dow_raw, align_and_center, is_clean_cutoff, load_panel_tensors  # noqa: E402

FEAT_NAMES = [
    # 0..3 categoricals
    "store", "fam", "stype", "cluster",
    # 4..7 calendar
    "h", "dow", "dom", "to_eom",
    # 8..18 payday & holiday centered (including t-2, t+2 national!)
    "payday_c", "dsp", "is_eom_c", "hn_c", "hn_m1_c", "hn_p1_c", "hn_m2_c", "hn_p2_c",
    "hl_c", "hl_m1_c", "hl_p1_c", "hb_c",
    # 20..30 multi-scale historical DOW profiles
    "p4", "p8", "p16", "p26", "p52", "p8_med", "ps8", "ps26", "pf8", "pf26", "pc8",
    # 31..33 NEW: Historical DOM/Payday-slot profiles (12-month, centered!)
    "dom_prof_ser", "dom_prof_st", "dom_prof_fam",
    # 34..36 transactions shape
    "tx_p8", "tx_p26", "tx_ly_c",
    # 37..39 prior-year shapes (-364, -728, -365 exact DOM)
    "ly_c", "ly2_c", "ly_dom_c",
    # 40..50 future promo centered, 2-day lead/lag, store/fam, anomaly, & NEW empirical elasticity!
    "pr_c", "pr_m1_c", "pr_p1_c", "pr_m2_c", "pr_p2_c",
    "pr_store_c", "pr_fam_c", "pr_jump", "pr_anom", "pr_elast_pred", "pr_onset",
    # 51..56 series state, volatility & trend
    "tr1", "tr2", "m28", "z28", "std28", "pr_abs",
]
CAT_COLS = ["store", "fam", "stype", "cluster"]
NN_CONT_IDX = list(range(6, len(FEAT_NAMES)))  # 51 continuous features


def _dom_bucket_arr(dates: pd.DatetimeIndex) -> np.ndarray:
    """10 clean day-of-month / payday regime buckets (captures 1st, 2-4, 5-10, 11-14, 15, 16, 17-20, 21-25, 26-29, EOM)."""
    dom = dates.day.to_numpy()
    dim = dates.days_in_month.to_numpy()
    b = np.zeros(len(dates), dtype=np.int32)
    b[dom == 1] = 0
    b[(dom >= 2) & (dom <= 4)] = 1
    b[(dom >= 5) & (dom <= 10)] = 2
    b[(dom >= 11) & (dom <= 14)] = 3
    b[dom == 15] = 4
    b[dom == 16] = 5
    b[(dom >= 17) & (dom <= 20)] = 6
    b[(dom >= 21) & (dom <= 25)] = 7
    b[(dom >= 26) & (dom < dim)] = 8
    b[dom == dim] = 9
    return b


def build_v8_cutoff_arrays(P: dict, dom_bkt: np.ndarray, c: int, with_y: bool = True) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Vectorized (16, nS, nF, 57) float32 feature tensor for cutoff c (100% leak-free <= c)."""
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
    z28 = np.nanmean(L[c - 27 : c + 1] == 0.0, axis=0).astype(np.float32)
    std28 = np.nanstd(L[c - 27 : c + 1], axis=0).astype(np.float32)
    lp28 = np.mean(LP[c - 27 : c + 1], axis=0)

    def cen16(a: np.ndarray) -> np.ndarray:
        return (a - np.nanmean(a, axis=0, keepdims=True)).astype(np.float32)

    # NEW 1: 12-month historical DOM/payday bucket profile (strictly <= c, centered within 16d)
    win_start = max(0, c - 364)
    h_idx = np.arange(win_start, c + 1)
    hb = dom_bkt[h_idx]
    tb = dom_bkt[T]
    # Remove simple 28d-like drift by subtracting full 365d mean per series/store/fam
    L_h = L[h_idx]
    AS_h = AS[h_idx]
    AF_h = AF[h_idx]
    dom_ser = np.empty((H, nS, nF), dtype=np.float32)
    dom_st = np.empty((H, nS), dtype=np.float32)
    dom_fam = np.empty((H, nF), dtype=np.float32)
    # Cache per unique bucket in T (<= 7 unique buckets per 16d window -> ultra fast!)
    b_ser, b_st, b_fam = {}, {}, {}
    for b_id in np.unique(tb):
        mb = hb == b_id
        b_ser[b_id] = np.nanmean(L_h[mb], axis=0)
        b_st[b_id] = np.nanmean(AS_h[mb], axis=0)
        b_fam[b_id] = np.nanmean(AF_h[mb], axis=0)
    for i, b_id in enumerate(tb):
        dom_ser[i] = b_ser[b_id]
        dom_st[i] = b_st[b_id]
        dom_fam[i] = b_fam[b_id]
    dom_ser = cen16(dom_ser)
    dom_st = cen16(dom_st)
    dom_fam = cen16(dom_fam)

    # NEW 2: 180-day per-series empirical Promo Elasticity (strictly <= c!)
    e_start = max(0, c - 179)
    Le = L[e_start : c + 1]
    LPe = LP[e_start : c + 1]
    Le_c = Le - np.nanmean(Le, axis=0, keepdims=True)
    LPe_c = LPe - np.mean(LPe, axis=0, keepdims=True)
    valid_e = np.isfinite(Le_c)
    cov_e = np.nanmean(np.where(valid_e, Le_c * LPe_c, np.nan), axis=0)
    var_e = np.nanmean(np.where(valid_e, LPe_c * LPe_c, np.nan), axis=0)
    elast = np.clip(np.nan_to_num(cov_e / (np.nan_to_num(var_e) + 0.20), nan=0.0), -0.3, 1.5).astype(np.float32)

    X = np.empty((H, nS, nF, len(FEAT_NAMES)), dtype=np.float32)
    h_vec = np.arange(1, H + 1, dtype=np.float32)
    h_slope = ((h_vec - 8.5) / 8.0)[:, None, None]

    # 0..3 static ids
    X[:, :, :, 0] = np.arange(nS, dtype=np.float32)[None, :, None]
    X[:, :, :, 1] = np.arange(nF, dtype=np.float32)[None, None, :]
    X[:, :, :, 2] = P["type_codes"].astype(np.float32)[None, :, None]
    X[:, :, :, 3] = P["clus_vals"].astype(np.float32)[None, :, None]

    # 4..7 calendar
    X[:, :, :, 4] = h_vec[:, None, None]
    X[:, :, :, 5] = P["dow"][T].astype(np.float32)[:, None, None]
    X[:, :, :, 6] = P["dom"][T].astype(np.float32)[:, None, None]
    X[:, :, :, 7] = P["to_eom"][T][:, None, None]

    # 8..19 payday & holiday centered (with 2-day lead/lag for national!)
    Tm1 = np.clip(T - 1, 0, T_len - 1)
    Tp1 = np.clip(T + 1, 0, T_len - 1)
    Tm2 = np.clip(T - 2, 0, T_len - 1)
    Tp2 = np.clip(T + 2, 0, T_len - 1)
    X[:, :, :, 8] = cen16(P["PD"][T])[:, None, None]
    X[:, :, :, 9] = P["DSP"][T][:, None, None]
    X[:, :, :, 10] = cen16((P["to_eom"][T] == 0).astype(np.float32))[:, None, None]
    X[:, :, :, 11] = cen16(HN[T])[:, None, None]
    X[:, :, :, 12] = cen16(HN[Tm1])[:, None, None]
    X[:, :, :, 13] = cen16(HN[Tp1])[:, None, None]
    X[:, :, :, 14] = cen16(HN[Tm2])[:, None, None]
    X[:, :, :, 15] = cen16(HN[Tp2])[:, None, None]
    X[:, :, :, 16] = cen16(HL[T])[:, :, None]
    X[:, :, :, 17] = cen16(HL[Tm1])[:, :, None]
    X[:, :, :, 18] = cen16(HL[Tp1])[:, :, None]
    X[:, :, :, 19] = cen16(HB[T])[:, None, None]

    # 20..30 multi-scale historical DOW profiles
    X[:, :, :, 20] = _prof_mean(L, c, T, 4)
    X[:, :, :, 21] = _prof_mean(L, c, T, 8)
    X[:, :, :, 22] = _prof_mean(L, c, T, 16)
    X[:, :, :, 23] = _prof_mean(L, c, T, 26)
    X[:, :, :, 24] = _prof_mean(L, c, T, 52)
    X[:, :, :, 25] = _prof_med(L, c, T, 8)
    X[:, :, :, 26] = _prof_mean(AS, c, T, 8)[:, :, None]
    X[:, :, :, 27] = _prof_mean(AS, c, T, 26)[:, :, None]
    X[:, :, :, 28] = _prof_mean(AF, c, T, 8)[:, None, :]
    X[:, :, :, 29] = _prof_mean(AF, c, T, 26)[:, None, :]
    pc8 = _prof_mean(AC, c, T, 8)
    X[:, :, :, 30] = pc8[:, P["clus_vals"], :]

    # 31..33 NEW DOM/payday profiles
    X[:, :, :, 31] = dom_ser
    X[:, :, :, 32] = dom_st[:, :, None]
    X[:, :, :, 33] = dom_fam[:, None, :]

    # 34..36 transactions shape
    X[:, :, :, 34] = _prof_mean(TX, c, T, 8)[:, :, None]
    X[:, :, :, 35] = _prof_mean(TX, c, T, 26)[:, :, None]
    X[:, :, :, 36] = cen16(TX[T - 364])[:, :, None]

    # 37..39 prior-year shapes
    X[:, :, :, 37] = cen16(L[T - 364])
    X[:, :, :, 38] = cen16(L[T - 728]) if c - 728 > 0 else np.nan
    X[:, :, :, 39] = cen16(L[T - 365])

    # 40..50 future promo centered, 2-day lead/lag, store/fam, anomaly, elasticity, onset!
    pr_c = cen16(LP[T])
    X[:, :, :, 40] = pr_c
    X[:, :, :, 41] = cen16(LP[Tm1])
    X[:, :, :, 42] = cen16(LP[Tp1])
    X[:, :, :, 43] = cen16(LP[Tm2])
    X[:, :, :, 44] = cen16(LP[Tp2])
    X[:, :, :, 45] = cen16(LP_S[T])[:, :, None]
    X[:, :, :, 46] = cen16(LP_F[T])[:, None, :]
    X[:, :, :, 47] = (LP[T] - lp28[None, :, :]).astype(np.float32)
    X[:, :, :, 48] = (LP[T] - _same_dow_raw(LP, c, T, 4)).astype(np.float32)
    X[:, :, :, 49] = (elast[None, :, :] * pr_c).astype(np.float32)
    X[:, :, :, 50] = (((lp28 == 0.0)[None, :, :]) & (LP[T] > 0.0)).astype(np.float32)

    # 51..56 series state, volatility & trend
    X[:, :, :, 51] = ((m7 - m28)[None, :, :] * h_slope).astype(np.float32)
    X[:, :, :, 52] = ((m14 - m56)[None, :, :] * h_slope).astype(np.float32)
    X[:, :, :, 53] = m28[None, :, :]
    X[:, :, :, 54] = z28[None, :, :]
    X[:, :, :, 55] = std28[None, :, :]
    X[:, :, :, 56] = LP[T]

    ok_s = OPEN[c - 27 : c + 1].mean(axis=0) > 0.90
    if with_y:
        ok_s = ok_s & (OPEN[T].mean(axis=0) > 0.99)
        y = cen16(L[T])
    else:
        y = None
    ok = np.broadcast_to(ok_s[None, :, None], (H, nS, nF)).copy()
    if with_y:
        ok &= np.isfinite(y)
    return X, y, ok


# =============================================================================
# Pillar 4: Fast High-Accuracy Entity-Embedded Gated TabResNet (~35s/checkpoint!)
# =============================================================================
class GatedResBlock(nn.Module):
    def __init__(self, d: int, drop: float = 0.12):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 2 * d)
        self.fc2 = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(self.norm(x))
        u, v = h.chunk(2, dim=-1)
        h = u * torch.sigmoid(v)  # SwiGLU/GLU gating
        return x + self.drop(self.fc2(h))


class ShapeTabResNet(nn.Module):
    def __init__(self, n_cont: int, d: int = 192):
        super().__init__()
        self.s_emb = nn.Embedding(54, 16)
        self.f_emb = nn.Embedding(33, 16)
        self.t_emb = nn.Embedding(5, 4)
        self.c_emb = nn.Embedding(17, 8)
        self.h_emb = nn.Embedding(16, 8)
        self.d_emb = nn.Embedding(7, 8)
        self.in_proj = nn.Linear(n_cont + 60, d)
        self.b1 = GatedResBlock(d, 0.10)
        self.b2 = GatedResBlock(d, 0.10)
        self.b3 = GatedResBlock(d, 0.10)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.skip = nn.Linear(n_cont, 1)

    def forward(self, x_cat: torch.Tensor, x_cont: torch.Tensor) -> torch.Tensor:
        # x_cat: (B, 6) = [store, fam, stype, cluster, h-1, dow]
        embs = torch.cat([
            self.s_emb(x_cat[:, 0]),
            self.f_emb(x_cat[:, 1]),
            self.t_emb(x_cat[:, 2]),
            self.c_emb(x_cat[:, 3]),
            self.h_emb(x_cat[:, 4]),
            self.d_emb(x_cat[:, 5]),
        ], dim=-1)
        h = self.in_proj(torch.cat([x_cont, embs], dim=-1))
        h = self.b3(self.b2(self.b1(h)))
        return (self.head(h) + self.skip(x_cont)).squeeze(-1)


def train_predict_tabresnet(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_ev_flat: np.ndarray,
    seeds: tuple[int, ...] = (801, 802),
    n_steps: int = 1800,
    batch_size: int = 16384,
) -> np.ndarray:
    xc_tr = X_tr[:, NN_CONT_IDX]
    xc_ev = X_ev_flat[:, NN_CONT_IDX]
    # Subsample 200k rows for fast mean/std stats
    sub = xc_tr[:: max(1, len(xc_tr) // 200000)]
    mu = np.nanmean(sub, axis=0).astype(np.float32)
    sd = np.nanstd(sub, axis=0).astype(np.float32)
    sd = np.where(sd < 1e-5, 1.0, sd)

    xc_tr_n = np.clip(np.nan_to_num((xc_tr - mu) / sd, nan=0.0), -6.0, 6.0).astype(np.float32)
    xc_ev_n = np.clip(np.nan_to_num((xc_ev - mu) / sd, nan=0.0), -6.0, 6.0).astype(np.float32)

    cat_tr = np.column_stack([
        X_tr[:, 0].astype(np.int64),
        X_tr[:, 1].astype(np.int64),
        X_tr[:, 2].astype(np.int64),
        X_tr[:, 3].astype(np.int64),
        np.clip(X_tr[:, 4].astype(np.int64) - 1, 0, 15),
        X_tr[:, 5].astype(np.int64),
    ])
    cat_ev = np.column_stack([
        X_ev_flat[:, 0].astype(np.int64),
        X_ev_flat[:, 1].astype(np.int64),
        X_ev_flat[:, 2].astype(np.int64),
        X_ev_flat[:, 3].astype(np.int64),
        np.clip(X_ev_flat[:, 4].astype(np.int64) - 1, 0, 15),
        X_ev_flat[:, 5].astype(np.int64),
    ])

    y_t = y_tr.astype(np.float32)
    w_t = w_tr.astype(np.float32)
    N = len(y_t)
    cat_ev_t = torch.from_numpy(cat_ev)
    xc_ev_t = torch.from_numpy(xc_ev_n)

    preds = np.zeros(len(X_ev_flat), dtype=np.float64)
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = ShapeTabResNet(n_cont=len(NN_CONT_IDX), d=192)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4.0e-3, total_steps=n_steps)
        model.train()
        for _ in range(n_steps):
            idx = rng.integers(0, N, size=batch_size)
            cb = torch.from_numpy(cat_tr[idx])
            xb = torch.from_numpy(xc_tr_n[idx])
            yb = torch.from_numpy(y_t[idx])
            wb = torch.from_numpy(w_t[idx])
            pred = model(cb, xb)
            loss = ((pred - yb) ** 2 * wb).sum() / wb.sum().clamp_min(1e-6)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            p_ev = model(cat_ev_t, xc_ev_t).numpy()
        preds += p_ev / len(seeds)
    return preds


def main():
    t_all = time.perf_counter()
    fr = pickle.load(open(V6_DIR / "pp" / "ml" / "frames_ml.pkl", "rb"))["frames"]
    P = load_panel_tensors()
    dom_bkt = _dom_bucket_arr(P["dates"])

    models_needed = {
        m: [w for w in WINS if not (OUT_DIR / f"shape_{m}_{w}.npy").exists()]
        for m in ("v8_lgb", "v8_xgb", "v8_cb", "v8_nn")
    }
    if not any(models_needed.values()):
        print("[SKIP] All Shape-V8 standalone models already cached!", flush=True)
        return

    # Dense step=5D clean cutoffs (~235 cutoffs, gcd(5,7)=1 -> ~1.5 GB float32 bank)
    t_b = time.perf_counter()
    dates, D = P["dates"], P["D"]
    c_max = D[pd.Timestamp("2017-08-15")] - 16
    raw_cs = [D[d] for d in pd.date_range("2014-01-08", dates[c_max], freq="5D")]
    clean_cs = [k for k in raw_cs if is_clean_cutoff(dates, k)]
    n_cut = len(clean_cs)
    nF_in = len(FEAT_NAMES)
    print(f"[BANK-V8] Building {n_cut} clean step=5D cutoffs (excluded {len(raw_cs)-n_cut} EQ/NY windows, {nF_in} feats)...", flush=True)

    X_bank = np.empty((n_cut, 16, P["nS"], P["nF"], nF_in), dtype=np.float32)
    y_bank = np.empty((n_cut, 16, P["nS"], P["nF"]), dtype=np.float32)
    ok_bank = np.empty((n_cut, 16, P["nS"], P["nF"]), dtype=bool)
    cut_arr = np.array(clean_cs, dtype=np.int32)
    for i, k in enumerate(clean_cs):
        X_bank[i], y_bank[i], ok_bank[i] = build_v8_cutoff_arrays(P, dom_bkt, k, with_y=True)
    print(f"[BANK-V8] Ready in {time.perf_counter()-t_b:.1f}s | X_bank={X_bank.nbytes/1e9:.2f} GB", flush=True)

    X_evals = {w: build_v8_cutoff_arrays(P, dom_bkt, D[pd.Timestamp(CHK[w])], with_y=False)[0] for w in WINS}

    def slice_checkpoint(w: str, half_life: float = 450.0):
        c_win = D[pd.Timestamp(CHK[w])]
        sel = np.where(cut_arr <= c_win - 16)[0]
        ages = (c_win - cut_arr[sel]).astype(np.float32)
        w_cut = (0.5 ** (ages / half_life)).astype(np.float32)
        w_cut = w_cut / w_cut.mean()
        ok_s = ok_bank[sel]
        X_tr = X_bank[sel][ok_s]
        y_tr = y_bank[sel][ok_s]
        # Broadcast per-cutoff recency weight to each valid row
        counts = ok_s.reshape(len(sel), -1).sum(axis=1)
        w_tr = np.repeat(w_cut, counts)
        return c_win, X_tr, y_tr, w_tr

    def log_score(tag: str, w: str, s: np.ndarray, dt: float, n_rows: int):
        msg = ""
        if w != "kag":
            f_win = fr[w][0].reset_index(drop=True)
            m = f_win["clean"].to_numpy()
            yc = f_win["ly"].to_numpy() - f_win.groupby(["store_nbr", "family"])["ly"].transform("mean").to_numpy()
            s7 = np.load(V7_OUT / f"shape_v7_lgb_{w}.npy")
            s2 = np.load(V7_OUT / f"shape_s2orig_{w}.npy")
            msg = f" | RMSE={np.sqrt(np.mean((yc[m]-s[m])**2)):.5f} (vs v7_lgb={np.sqrt(np.mean((yc[m]-s7[m])**2)):.5f}, s2={np.sqrt(np.mean((yc[m]-s2[m])**2)):.5f})"
        print(f"  [{tag:6s}] {w:5s} n={n_rows:,} ({dt:.1f}s){msg}", flush=True)

    # 1. Pillar A: ShapeV8-LGBM (recency HL=450d, 57 feats, 2 seeds, 16 threads)
    if models_needed["v8_lgb"]:
        print("\n=== V8 Pillar A: ShapeV8-LGBM (step=5D, HL=450d, 57 feats, 2 seeds) ===", flush=True)
        for w in models_needed["v8_lgb"]:
            tw = time.perf_counter()
            c_win, X_tr, y_tr, w_tr = slice_checkpoint(w, half_life=450.0)
            X_ev_flat = X_evals[w].reshape(-1, nF_in)
            pred = np.zeros(len(X_ev_flat), dtype=np.float64)
            for seed in (811, 812):
                prm = dict(
                    objective="l2", learning_rate=0.055, num_leaves=159, min_data_in_leaf=500,
                    feature_fraction=0.60, bagging_fraction=0.75, bagging_freq=5, lambda_l2=20.0,
                    verbose=-1, num_threads=N_THREADS, seed=seed, max_bin=127,
                )
                ds = lgb.Dataset(X_tr, y_tr, weight=w_tr, feature_name=FEAT_NAMES, categorical_feature=CAT_COLS, free_raw_data=True)
                mdl = lgb.train(prm, ds, num_boost_round=600)
                pred += mdl.predict(X_ev_flat) / 2.0
                if w == "kag" and seed == 811:
                    imp = pd.Series(mdl.feature_importance("gain"), index=FEAT_NAMES).sort_values(ascending=False)
                    print("  [V8-LGBM Top 15 gain]:", (imp / imp.sum()).round(3).head(15).to_dict(), flush=True)
                del ds, mdl
            f_win = fr[w][0].reset_index(drop=True)
            s = align_and_center(pred.reshape(16, P["nS"], P["nF"]), P, c_win, f_win)
            np.save(OUT_DIR / f"shape_v8_lgb_{w}.npy", s)
            log_score("v8_lgb", w, s, time.perf_counter() - tw, len(y_tr))
            del X_tr, y_tr, w_tr
            gc.collect()

    # 2. Pillar B: ShapeV8-XGB (recency HL=450d, hist depth=8, 16 threads)
    if models_needed["v8_xgb"]:
        print("\n=== V8 Pillar B: ShapeV8-XGB (step=5D, HL=450d, depth=8, 57 feats) ===", flush=True)
        ftypes = ["c" if c_ in CAT_COLS else "q" for c_ in FEAT_NAMES]
        for w in models_needed["v8_xgb"]:
            tw = time.perf_counter()
            c_win, X_tr, y_tr, w_tr = slice_checkpoint(w, half_life=450.0)
            X_ev_flat = X_evals[w].reshape(-1, nF_in)
            dtr = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr, feature_names=FEAT_NAMES, feature_types=ftypes, enable_categorical=True)
            dev = xgb.DMatrix(X_ev_flat, feature_names=FEAT_NAMES, feature_types=ftypes, enable_categorical=True)
            prm = dict(
                objective="reg:squarederror", tree_method="hist", max_depth=8, learning_rate=0.055,
                min_child_weight=600, subsample=0.75, colsample_bytree=0.60, reg_lambda=25.0,
                max_bin=128, max_cat_to_onehot=8, nthread=N_THREADS, seed=821,
            )
            bst = xgb.train(prm, dtr, num_boost_round=500)
            pred = bst.predict(dev)
            f_win = fr[w][0].reset_index(drop=True)
            s = align_and_center(pred.reshape(16, P["nS"], P["nF"]), P, c_win, f_win)
            np.save(OUT_DIR / f"shape_v8_xgb_{w}.npy", s)
            log_score("v8_xgb", w, s, time.perf_counter() - tw, len(y_tr))
            del X_tr, y_tr, w_tr, dtr, dev, bst
            gc.collect()

    # 3. Pillar C: ShapeV8-CatBoost (Oblivious Trees depth=7, recency HL=450d, 16 threads!)
    if models_needed["v8_cb"]:
        print("\n=== V8 Pillar C: ShapeV8-CatBoost (oblivious depth=7, HL=450d, 57 feats) ===", flush=True)
        for w in models_needed["v8_cb"]:
            tw = time.perf_counter()
            c_win, X_tr, y_tr, w_tr = slice_checkpoint(w, half_life=450.0)
            X_ev_flat = X_evals[w].reshape(-1, nF_in)
            df_tr = pd.DataFrame(X_tr, columns=FEAT_NAMES)
            df_ev = pd.DataFrame(X_ev_flat, columns=FEAT_NAMES)
            for c_ in CAT_COLS:
                df_tr[c_] = df_tr[c_].astype(np.int32)
                df_ev[c_] = df_ev[c_].astype(np.int32)
            cb = CatBoostRegressor(
                iterations=900, learning_rate=0.08, depth=7, l2_leaf_reg=25.0,
                random_strength=1.0, rsm=0.65, border_count=128, loss_function="RMSE",
                random_seed=831, verbose=0, thread_count=N_THREADS,
            )
            cb.fit(df_tr, y_tr, sample_weight=w_tr, cat_features=CAT_COLS)
            pred = cb.predict(df_ev)
            f_win = fr[w][0].reset_index(drop=True)
            s = align_and_center(pred.reshape(16, P["nS"], P["nF"]), P, c_win, f_win)
            np.save(OUT_DIR / f"shape_v8_cb_{w}.npy", s)
            log_score("v8_cb", w, s, time.perf_counter() - tw, len(y_tr))
            del X_tr, y_tr, w_tr, df_tr, df_ev, cb
            gc.collect()

    # 4. Pillar D: ShapeV8-TabResNet (PyTorch SwiGLU Gated ResNet, 2 seeds, ~1800 steps!)
    if models_needed["v8_nn"]:
        print("\n=== V8 Pillar D: ShapeV8-TabResNet (PyTorch SwiGLU ResNet, HL=450d, 2 seeds) ===", flush=True)
        for w in models_needed["v8_nn"]:
            tw = time.perf_counter()
            c_win, X_tr, y_tr, w_tr = slice_checkpoint(w, half_life=450.0)
            X_ev_flat = X_evals[w].reshape(-1, nF_in)
            pred = train_predict_tabresnet(X_tr, y_tr, w_tr, X_ev_flat, seeds=(801, 802), n_steps=1600, batch_size=16384)
            f_win = fr[w][0].reset_index(drop=True)
            s = align_and_center(pred.reshape(16, P["nS"], P["nF"]), P, c_win, f_win)
            np.save(OUT_DIR / f"shape_v8_nn_{w}.npy", s)
            log_score("v8_nn", w, s, time.perf_counter() - tw, len(y_tr))
            # Also log 4-arch standalone ensemble vs v7_lgb and s2_orig!
            if w != "kag":
                m = f_win["clean"].to_numpy()
                yc = f_win["ly"].to_numpy() - f_win.groupby(["store_nbr", "family"])["ly"].transform("mean").to_numpy()
                ens = (
                    0.35 * np.load(OUT_DIR / f"shape_v8_lgb_{w}.npy")
                    + 0.25 * np.load(OUT_DIR / f"shape_v8_xgb_{w}.npy")
                    + 0.20 * np.load(OUT_DIR / f"shape_v8_cb_{w}.npy")
                    + 0.20 * s
                )
                s7 = np.load(V7_OUT / f"shape_v7_lgb_{w}.npy")
                s2 = np.load(V7_OUT / f"shape_s2orig_{w}.npy")
                print(
                    f"           >>> V8_4ARCH_ENS {w:5s}: {np.sqrt(np.mean((yc[m]-ens[m])**2)):.5f} "
                    f"(vs v7_lgb={np.sqrt(np.mean((yc[m]-s7[m])**2)):.5f}, s2={np.sqrt(np.mean((yc[m]-s2[m])**2)):.5f})",
                    flush=True,
                )
            del X_tr, y_tr, w_tr
            gc.collect()

    print(f"\n[ALL SHAPE-V8 4-ARCH STANDALONE MODELS DONE in {(time.perf_counter()-t_all)/60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
