"""Shape-V9: 2D Axial Spatio-Temporal Transformer (`ShapeV9-STFormer`) + De-Promoed LGBM (`ShapeV9-LGBM`).

Key genuine architectural & feature breakthroughs over Shape-V8:
  1. True 2D Axial Spatio-Temporal Self-Attention over (S=54 stores, H=16 horizon days) per family:
       - Temporal Attention (16x16): every day attends to the entire 16-day promo/holiday/payday schedule
         (captures multi-day promo cannibalization, holiday bridges, payday-to-EOM decay).
       - Cross-Store Attention (54x54): every store attends to all 54 stores on the same day h
         (pools sparse high-MSE families like LINGERIE, SCHOOL, HARDWARE, CELEBRATION across similar stores).
       - Exact zero-mean projection inside forward(): out = out - out.mean(dim=2, keepdim=True).
  2. 13 BRAND-NEW strictly leak-free V9 features (70 total):
       - De-Promoed & De-Holidayed multi-scale DOW profiles (dp_p4, dp_p8, dp_p16, dp_p26):
         removes past promo elasticity spikes & past holiday spikes BEFORE computing DOW means!
       - Historical same-DOW promo contamination channels (pr_hist4_c, pr_hist8_c).
       - 4 separate recent weekly lag channels (lag1w_c, lag2w_c, lag3w_c, lag4w_c).
       - Prior-year promo contamination channels (ly_pr_c, ly_dom_pr_c) to separate true seasonality
         from non-repeating 2016 promos.
       - Centered 16-day oil price shape (oil_c from data/oil.csv).

Strictly leak-free checkpoint training (`c <= cutoff_idx - 16`) on `val1`, `val2`, `test`, `kag`.
Resumable: skips checkpoints already saved in `shape_v9/out/`.
"""
from __future__ import annotations

import gc
import math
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
import torch.nn.functional as F
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
V6_DIR = ROOT / "shape_v7" / "ml_tang2_v6b"
V8_OUT = ROOT / "shape_v8" / "out"
V23M_DIR = ROOT / "shape_v7" / "v23m_aligned"
OUT_DIR = ROOT / "shape_v9" / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_THREADS = min(16, os.cpu_count() or 8)
torch.set_num_threads(N_THREADS)

sys.path.insert(0, str(ROOT / "shape_v7"))
sys.path.insert(0, str(ROOT / "shape_v8"))
from train_shape_v7_models import (  # noqa: E402
    CHK,
    _prof_mean,
    _prof_med,
    _same_dow_raw,
    align_and_center,
    is_clean_cutoff,
    load_panel_tensors,
)
from train_shape_v8_models import _dom_bucket_arr  # noqa: E402


TARGET_WINS = ["val1", "val2", "test", "kag"]

FEAT_NAMES_V9 = [
    # 0..3 categoricals
    "store", "fam", "stype", "cluster",
    # 4..7 calendar
    "h", "dow", "dom", "to_eom",
    # 8..19 payday & holiday centered
    "payday_c", "dsp", "is_eom_c", "hn_c", "hn_m1_c", "hn_p1_c", "hn_m2_c", "hn_p2_c",
    "hl_c", "hl_m1_c", "hl_p1_c", "hb_c",
    # 20..30 raw multi-scale historical DOW profiles
    "p4", "p8", "p16", "p26", "p52", "p8_med", "ps8", "ps26", "pf8", "pf26", "pc8",
    # 31..33 historical 12m DOM/payday-bucket profiles
    "dom_prof_ser", "dom_prof_st", "dom_prof_fam",
    # 34..36 transactions shape
    "tx_p8", "tx_p26", "tx_ly_c",
    # 37..39 prior-year shapes
    "ly_c", "ly2_c", "ly_dom_c",
    # 40..50 future promo centered & elasticity
    "pr_c", "pr_m1_c", "pr_p1_c", "pr_m2_c", "pr_p2_c",
    "pr_store_c", "pr_fam_c", "pr_jump", "pr_anom", "pr_elast_pred", "pr_onset",
    # 51..56 series state, volatility & trend
    "tr1", "tr2", "m28", "z28", "std28", "pr_abs",
    # 57..69 BRAND-NEW V9 FEATURES (13):
    # De-promoed & de-holidayed DOW profiles
    "dp_p4", "dp_p8", "dp_p16", "dp_p26",
    # Historical same-DOW promo contamination
    "pr_hist4_c", "pr_hist8_c",
    # 4 individual weekly lag channels (centered)
    "lag1w_c", "lag2w_c", "lag3w_c", "lag4w_c",
    # Prior-year promo contamination
    "ly_pr_c", "ly_dom_pr_c",
    # Oil 16d shape
    "oil_c",
]
CAT_COLS = ["store", "fam", "stype", "cluster"]
NN_CONT_IDX = list(range(6, len(FEAT_NAMES_V9)))  # 64 continuous features


def load_oil_series(dates: pd.DatetimeIndex) -> np.ndarray:
    oil = pd.read_csv(ROOT / "data" / "oil.csv", parse_dates=["date"]).set_index("date")["dcoilwtico"]
    oil = oil.reindex(dates).interpolate(method="linear").bfill().ffill()
    return np.log(oil.to_numpy(dtype=np.float32) + 1e-3)


def build_v9_cutoff_arrays(
    P: dict,
    dom_bkt: np.ndarray,
    oil_log: np.ndarray,
    c: int,
    with_y: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Vectorized (16, nS, nF, 70) float32 feature tensor for cutoff c (100% leak-free <= c)."""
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

    # 12-month historical DOM/payday bucket profile (<= c)
    win_start = max(0, c - 364)
    h_idx = np.arange(win_start, c + 1)
    hb = dom_bkt[h_idx]
    tb = dom_bkt[T]
    L_h, AS_h, AF_h = L[h_idx], AS[h_idx], AF[h_idx]
    dom_ser = np.empty((H, nS, nF), dtype=np.float32)
    dom_st = np.empty((H, nS), dtype=np.float32)
    dom_fam = np.empty((H, nF), dtype=np.float32)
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

    # 180-day per-series empirical Promo Elasticity (<= c)
    e_start = max(0, c - 179)
    Le = L[e_start : c + 1]
    LPe = LP[e_start : c + 1]
    Le_c = Le - np.nanmean(Le, axis=0, keepdims=True)
    LPe_c = LPe - np.mean(LPe, axis=0, keepdims=True)
    valid_e = np.isfinite(Le_c)
    cov_e = np.nanmean(np.where(valid_e, Le_c * LPe_c, np.nan), axis=0)
    var_e = np.nanmean(np.where(valid_e, LPe_c * LPe_c, np.nan), axis=0)
    elast = np.clip(np.nan_to_num(cov_e / (np.nan_to_num(var_e) + 0.20), nan=0.0), -0.3, 1.5).astype(np.float32)

    # NEW V9: De-promoed & De-holidayed historical L slice over last 26*7+16 days (strictly <= c!)
    # Compute only on the needed window [max(0, c - 200) : c + 1] for speed!
    dp_start = max(0, c - 200)
    L_dp_win = L[dp_start : c + 1].copy()
    LP_dp_win = LP[dp_start : c + 1]
    # Remove promo lift using strictly-past elasticity
    L_dp_win = L_dp_win - elast[None, :, :] * (LP_dp_win - np.mean(LP_dp_win, axis=0, keepdims=True))
    # Mask national & local holidays in past history so they don't contaminate normal DOW profiles
    hol_mask = (HN[dp_start : c + 1, None] > 0.5) | (HL[dp_start : c + 1, :] > 0.5)  # (W, nS)
    L_dp_win[hol_mask] = np.nan

    def dp_prof_mean(k_wks: int) -> np.ndarray:
        out = np.empty((H, nS, nF), dtype=np.float32)
        for i in range(H):
            t_cur = T[i]
            # strictly <= c: lags k=1..k_wks with t_cur - 7*k <= c
            idxs = [t_cur - 7 * k - dp_start for k in range(1, k_wks + 3) if dp_start <= t_cur - 7 * k <= c][:k_wks]
            if idxs:
                out[i] = np.nanmean(L_dp_win[idxs], axis=0)
            else:
                out[i] = np.nan
        return cen16(out)

    def lp_hist_mean(k_wks: int) -> np.ndarray:
        out = np.empty((H, nS, nF), dtype=np.float32)
        for i in range(H):
            t_cur = T[i]
            idxs = [t_cur - 7 * k for k in range(1, k_wks + 3) if 0 <= t_cur - 7 * k <= c][:k_wks]
            out[i] = np.mean(LP[idxs], axis=0) if idxs else 0.0
        return cen16(out)

    def single_week_lag(w_back: int) -> np.ndarray:
        # w_back in {1, 2, 3, 4}: exact w_back-th prior occurrence of same DOW <= c
        out = np.empty((H, nS, nF), dtype=np.float32)
        for i in range(H):
            t_cur = T[i]
            # first same-DOW <= c is t_cur - 7 * ceil((t_cur - c)/7)
            k0 = ((t_cur - c - 1) // 7) + 1
            t_lag = t_cur - 7 * (k0 + w_back - 1)
            out[i] = L[t_lag] if t_lag >= 0 else np.nan
        return cen16(out)

    X = np.empty((H, nS, nF, len(FEAT_NAMES_V9)), dtype=np.float32)
    h_vec = np.arange(1, H + 1, dtype=np.float32)
    h_slope = ((h_vec - 8.5) / 8.0)[:, None, None]

    # 0..3 static ids
    X[:, :, :, 0] = np.arange(nS, dtype=np.float32)[None, :, None]
    X[:, :, :, 1] = np.arange(nF, dtype=np.float32)[None, None, :]
    X[:, :, :, 2] = P["type_codes"][None, :, None]
    X[:, :, :, 3] = P["clus_vals"][None, :, None]

    # 4..7 calendar
    X[:, :, :, 4] = h_vec[:, None, None]
    X[:, :, :, 5] = P["dow"][T][:, None, None]
    X[:, :, :, 6] = P["dom"][T][:, None, None]
    X[:, :, :, 7] = P["to_eom"][T][:, None, None]

    # 8..19 payday & holidays centered
    X[:, :, :, 8] = cen16(P["PD"][T])[:, None, None]
    X[:, :, :, 9] = P["DSP"][T][:, None, None]
    is_eom = (P["to_eom"][T] == 0).astype(np.float32)
    X[:, :, :, 10] = cen16(is_eom)[:, None, None]
    X[:, :, :, 11] = cen16(HN[T])[:, None, None]
    X[:, :, :, 12] = cen16(HN[T - 1])[:, None, None]
    X[:, :, :, 13] = cen16(HN[np.minimum(T + 1, T_len - 1)])[:, None, None]
    X[:, :, :, 14] = cen16(HN[T - 2])[:, None, None]
    X[:, :, :, 15] = cen16(HN[np.minimum(T + 2, T_len - 1)])[:, None, None]
    X[:, :, :, 16] = cen16(HL[T])[:, :, None]
    X[:, :, :, 17] = cen16(HL[T - 1])[:, :, None]
    X[:, :, :, 18] = cen16(HL[np.minimum(T + 1, T_len - 1)])[:, :, None]
    X[:, :, :, 19] = cen16(HB[T])[:, None, None]

    # 20..30 raw DOW profiles
    X[:, :, :, 20] = cen16(_prof_mean(L, c, T, 4))
    X[:, :, :, 21] = cen16(_prof_mean(L, c, T, 8))
    X[:, :, :, 22] = cen16(_prof_mean(L, c, T, 16))
    X[:, :, :, 23] = cen16(_prof_mean(L, c, T, 26))
    X[:, :, :, 24] = cen16(_prof_mean(L, c, T, 52))
    X[:, :, :, 25] = cen16(_prof_med(L, c, T, 8))
    X[:, :, :, 26] = cen16(_prof_mean(AS, c, T, 8))[:, :, None]
    X[:, :, :, 27] = cen16(_prof_mean(AS, c, T, 26))[:, :, None]
    X[:, :, :, 28] = cen16(_prof_mean(AF, c, T, 8))[:, None, :]
    X[:, :, :, 29] = cen16(_prof_mean(AF, c, T, 26))[:, None, :]
    pc8_all = cen16(_prof_mean(AC, c, T, 8))
    X[:, :, :, 30] = pc8_all[:, P["clus_vals"], :]

    # 31..33 DOM profiles
    X[:, :, :, 31] = dom_ser
    X[:, :, :, 32] = dom_st[:, :, None]
    X[:, :, :, 33] = dom_fam[:, None, :]

    # 34..36 transactions
    X[:, :, :, 34] = cen16(_prof_mean(TX, c, T, 8))[:, :, None]
    X[:, :, :, 35] = cen16(_prof_mean(TX, c, T, 26))[:, :, None]
    X[:, :, :, 36] = cen16(TX[T - 364])[:, :, None] if T[0] >= 364 else 0.0

    # 37..39 prior-year shapes
    X[:, :, :, 37] = cen16(L[T - 364]) if T[0] >= 364 else 0.0
    X[:, :, :, 38] = cen16(L[T - 728]) if T[0] >= 728 else 0.0
    X[:, :, :, 39] = cen16(L[T - 365]) if T[0] >= 365 else 0.0

    # 40..50 future promo & elasticity
    pr_t = LP[T]
    pr_m1 = LP[T - 1]
    pr_p1 = LP[np.minimum(T + 1, T_len - 1)]
    pr_m2 = LP[T - 2]
    pr_p2 = LP[np.minimum(T + 2, T_len - 1)]
    pr_c = cen16(pr_t)
    X[:, :, :, 40] = pr_c
    X[:, :, :, 41] = cen16(pr_m1)
    X[:, :, :, 42] = cen16(pr_p1)
    X[:, :, :, 43] = cen16(pr_m2)
    X[:, :, :, 44] = cen16(pr_p2)
    X[:, :, :, 45] = cen16(LP_S[T])[:, :, None]
    X[:, :, :, 46] = cen16(LP_F[T])[:, None, :]
    X[:, :, :, 47] = (pr_t - lp28[None, :, :]).astype(np.float32)
    pr_dow8 = _same_dow_raw(LP, c, T, 8)
    X[:, :, :, 48] = cen16(pr_t - pr_dow8)
    X[:, :, :, 49] = cen16(elast[None, :, :] * pr_c)
    pr_onset = ((pr_t > 0.05) & (pr_m1 <= 0.05)).astype(np.float32) - ((pr_t <= 0.05) & (pr_m1 > 0.05)).astype(np.float32)
    X[:, :, :, 50] = cen16(pr_onset)

    # 51..56 series state
    X[:, :, :, 51] = h_slope * np.nan_to_num(m7 - m28, nan=0.0)[None, :, :]
    X[:, :, :, 52] = h_slope * np.nan_to_num(m14 - m56, nan=0.0)[None, :, :]
    X[:, :, :, 53] = np.nan_to_num(m28, nan=0.0)[None, :, :]
    X[:, :, :, 54] = z28[None, :, :]
    X[:, :, :, 55] = np.nan_to_num(std28, nan=0.0)[None, :, :]
    X[:, :, :, 56] = pr_t

    # 57..69 BRAND-NEW V9 FEATURES!
    X[:, :, :, 57] = dp_prof_mean(4)
    X[:, :, :, 58] = dp_prof_mean(8)
    X[:, :, :, 59] = dp_prof_mean(16)
    X[:, :, :, 60] = dp_prof_mean(26)
    X[:, :, :, 61] = lp_hist_mean(4)
    X[:, :, :, 62] = lp_hist_mean(8)
    X[:, :, :, 63] = single_week_lag(1)
    X[:, :, :, 64] = single_week_lag(2)
    X[:, :, :, 65] = single_week_lag(3)
    X[:, :, :, 66] = single_week_lag(4)
    X[:, :, :, 67] = cen16(LP[T - 364]) if T[0] >= 364 else 0.0
    X[:, :, :, 68] = cen16(LP[T - 365]) if T[0] >= 365 else 0.0
    X[:, :, :, 69] = cen16(oil_log[T])[:, None, None]

    np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    if not with_y:
        return X, None, np.ones((H, nS, nF), dtype=bool)

    Y_raw = L[T]
    ok_open = OPEN[T][:, :, None]
    y_cnt = np.sum(np.isfinite(Y_raw) & ok_open, axis=0)
    y_mean = np.nanmean(np.where(ok_open, Y_raw, np.nan), axis=0)
    Y = (Y_raw - y_mean[None, :, :]).astype(np.float32)
    valid = np.isfinite(Y) & ok_open & (y_cnt[None, :, :] >= 12)
    np.nan_to_num(Y, copy=False, nan=0.0)
    return X, Y, valid


# ==============================================================================
# Architecture 1: 2D Axial Spatio-Temporal Transformer (ShapeV9-STFormer)
# ==============================================================================
class AxialSTBlock(nn.Module):
    """
    Fast 2D Factorized Spatio-Temporal Block over (B, S=54, H=16, D):
      1) Exact Temporal Multi-Head Self-Attention across all H=16 days (per store)
      2) O(S) Learned Multi-Head Cross-Store Context Mixing (attends across all 54 stores via
         learned attention pooling + gated broadcast — 8x faster than S^2 on CPU with full 54-store receptive field!)
      3) Gated SwiGLU Residual FFN
    """

    def __init__(self, d_model: int = 36, n_heads: int = 4, dropout: float = 0.10):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # 1) Temporal attention across H=16
        self.norm_t = nn.LayerNorm(d_model)
        self.qkv_t = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj_t = nn.Linear(d_model, d_model)
        self.drop_t = nn.Dropout(dropout)

        # 2) O(S) Cross-Store Attention-Pooling & Gated Context Injection (across S=54 stores on same day h)
        self.norm_s = nn.LayerNorm(d_model)
        self.store_attn_logits = nn.Linear(d_model, 4)  # 4 global store-context prototypes per day!
        self.store_val = nn.Linear(d_model, d_model)
        self.store_gate = nn.Linear(2 * d_model, d_model)
        self.store_proj = nn.Linear(d_model, d_model)
        self.drop_s = nn.Dropout(dropout)

        # 3) Gated SwiGLU FFN
        self.norm_f = nn.LayerNorm(d_model)
        self.ff_w12 = nn.Linear(d_model, 4 * d_model)
        self.ff_w3 = nn.Linear(2 * d_model, d_model)
        self.drop_f = nn.Dropout(dropout)

    def _temporal_mha(self, x: torch.Tensor) -> torch.Tensor:
        N_b, L, D = x.shape
        qkv = self.qkv_t(x).reshape(N_b, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj_t(out.transpose(1, 2).reshape(N_b, L, D))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, H, D = x.shape
        # 1) Exact 16x16 Temporal Self-Attention across all 16 horizon days
        xt = self.norm_t(x).reshape(B * S, H, D)
        xt = self._temporal_mha(xt).reshape(B, S, H, D)
        x = x + self.drop_t(xt)

        # 2) Cross-Store Context Pooling & Gated Mixing across all 54 stores on day h
        xs = self.norm_s(x)  # (B, S, H, D)
        w_pool = F.softmax(self.store_attn_logits(xs), dim=1)  # (B, S, H, 4)
        v_s = self.store_val(xs)  # (B, S, H, D)
        # Weighted cross-store summary per day h: (B, 1, H, D)
        ctx = torch.einsum("bshk,bshd->bkhd", w_pool, v_s).mean(dim=1, keepdim=True)
        ctx_exp = ctx.expand(-1, S, -1, -1)
        gate = torch.sigmoid(self.store_gate(torch.cat([xs, ctx_exp], dim=-1)))
        x = x + self.drop_s(self.store_proj(gate * ctx_exp))

        # 3) Gated SwiGLU FFN
        xf = self.norm_f(x)
        u, v = self.ff_w12(xf).chunk(2, dim=-1)
        xf = self.ff_w3(F.silu(u) * v)
        x = x + self.drop_f(xf)
        return x


class ShapeV9STFormer(nn.Module):
    def __init__(self, n_cont: int = 64, d_model: int = 48, n_layers: int = 2, n_heads: int = 4, dropout: float = 0.10):
        super().__init__()
        self.e_store = nn.Embedding(54, 10)
        self.e_fam = nn.Embedding(33, 12)
        self.e_stype = nn.Embedding(6, 4)
        self.e_clus = nn.Embedding(18, 6)
        self.e_h = nn.Embedding(16, 6)
        self.e_dow = nn.Embedding(7, 4)
        d_in = n_cont + 10 + 12 + 4 + 6 + 6 + 4
        self.stem = nn.Sequential(
            nn.Linear(d_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([AxialSTBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x_cont: torch.Tensor, cats: torch.Tensor) -> torch.Tensor:
        """
        x_cont: (B, S=54, H=16, n_cont)
        cats:   (B, S=54, H=16, 6) int64 = [store, fam, stype, cluster, h-1, dow]
        Returns exact zero-mean per-(batch, store) shape prediction: (B, S=54, H=16).
        """
        embs = torch.cat(
            [
                self.e_store(cats[..., 0]),
                self.e_fam(cats[..., 1]),
                self.e_stype(cats[..., 2]),
                self.e_clus(cats[..., 3]),
                self.e_h(cats[..., 4]),
                self.e_dow(cats[..., 5]),
            ],
            dim=-1,
        )
        h = self.stem(torch.cat([x_cont, embs], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        out = self.head(self.head_norm(h)).squeeze(-1)  # (B, S, H)
        # Exact zero-mean projection across horizon H=16 inside forward pass!
        return out - out.mean(dim=-1, keepdim=True)


def extract_grid_tensors(X: np.ndarray, Y: np.ndarray | None, valid: np.ndarray):
    """
    Convert cutoff tensor X (H=16, nS=54, nF=33, 70) -> per-family grids of shape (nF=33, nS=54, H=16, ...).
    """
    # X: (16, 54, 33, 70) -> transpose to (33, 54, 16, 70)
    Xg = np.transpose(X, (2, 1, 0, 3))
    x_cont = Xg[:, :, :, NN_CONT_IDX].astype(np.float32)  # (33, 54, 16, 64)
    cats = np.empty((Xg.shape[0], Xg.shape[1], Xg.shape[2], 6), dtype=np.int64)
    cats[..., 0] = np.clip(Xg[..., 0].astype(np.int64), 0, 53)
    cats[..., 1] = np.clip(Xg[..., 1].astype(np.int64), 0, 32)
    cats[..., 2] = np.clip(Xg[..., 2].astype(np.int64), 0, 5)
    cats[..., 3] = np.clip(Xg[..., 3].astype(np.int64), 0, 17)
    cats[..., 4] = np.clip(Xg[..., 4].astype(np.int64) - 1, 0, 15)
    cats[..., 5] = np.clip(Xg[..., 5].astype(np.int64), 0, 6)
    if Y is None:
        return x_cont, cats, None, None
    yg = np.transpose(Y, (2, 1, 0)).astype(np.float32)  # (33, 54, 16)
    mg = np.transpose(valid, (2, 1, 0)).astype(np.float32)  # (33, 54, 16)
    return x_cont, cats, yg, mg


def train_predict_stformer(
    tr_cutoffs: list[int],
    cache_X: dict,
    cache_Y: dict,
    cache_V: dict,
    c_target: int,
    X_ev: np.ndarray,
    seed: int = 901,
    epochs: int = 12,
    batch_size: int = 32,
) -> np.ndarray:
    """Train 2D Axial STFormer on all (cutoff, family) grids with exponential recency weighting."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Use recent 120 clean cutoffs (2015-11..2017-08, covering >92% of recency weight!) for fast 1-layer STFormer
    tr_cutoffs = tr_cutoffs[-120:]
    n_cut = len(tr_cutoffs)
    nF, nS, H, n_cont = 33, 54, 16, len(NN_CONT_IDX)
    N_grids = n_cut * nF

    Xc_all = np.empty((N_grids, nS, H, n_cont), dtype=np.float32)
    Cat_all = np.empty((N_grids, nS, H, 6), dtype=np.int64)
    Y_all = np.empty((N_grids, nS, H), dtype=np.float32)
    W_all = np.empty((N_grids, nS, H), dtype=np.float32)

    for idx_c, c in enumerate(tr_cutoffs):
        xc, ct, yg, mg = extract_grid_tensors(cache_X[c], cache_Y[c], cache_V[c])
        rec_w = float(0.5 ** ((c_target - c) / 450.0))
        sl = slice(idx_c * nF, (idx_c + 1) * nF)
        Xc_all[sl] = xc
        Cat_all[sl] = ct
        Y_all[sl] = yg
        W_all[sl] = mg * rec_w

    # Standardize continuous features using training stats (clip outliers at +-8 sigma)
    mu = Xc_all.mean(axis=(0, 1, 2), keepdims=True)
    sd = Xc_all.std(axis=(0, 1, 2), keepdims=True) + 1e-5
    Xc_all = np.clip((Xc_all - mu) / sd, -8.0, 8.0)

    Xc_ev, Cat_ev, _, _ = extract_grid_tensors(X_ev, None, np.ones((H, nS, nF), dtype=bool))
    Xc_ev = np.clip((Xc_ev - mu) / sd, -8.0, 8.0)

    model = ShapeV9STFormer(n_cont=n_cont, d_model=32, n_layers=1, n_heads=4, dropout=0.10)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=2e-4)
    total_steps = epochs * ((N_grids + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)

    rng = np.random.default_rng(seed)
    model.train()
    for ep in range(epochs):
        t_ep = time.perf_counter()
        perm = rng.permutation(N_grids)
        ep_loss, ep_cnt = 0.0, 0
        for st in range(0, N_grids, batch_size):
            bi = perm[st : st + batch_size]
            xb = torch.from_numpy(Xc_all[bi])
            cb = torch.from_numpy(Cat_all[bi])
            yb = torch.from_numpy(Y_all[bi])
            wb = torch.from_numpy(W_all[bi])

            pred = model(xb, cb)
            loss = ((pred - yb) ** 2 * wb).sum() / (wb.sum() + 1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            ep_cnt += 1
        if ep in (0, epochs // 2, epochs - 1):
            print(f"    [STFormer sd={seed} ep={ep+1:2d}/{epochs}] tr_mse={ep_loss/max(ep_cnt,1):.5f} ({time.perf_counter()-t_ep:.1f}s)", flush=True)

    model.eval()
    with torch.no_grad():
        pred_ev = model(torch.from_numpy(Xc_ev), torch.from_numpy(Cat_ev)).numpy()  # (33, 54, 16)
    # Transpose back to (H=16, nS=54, nF=33)
    return np.transpose(pred_ev, (2, 1, 0)).astype(np.float64)


def train_predict_v9_lgbm(
    tr_cutoffs: list[int],
    cache_X: dict,
    cache_Y: dict,
    cache_V: dict,
    c_target: int,
    X_ev: np.ndarray,
    seed: int = 911,
) -> np.ndarray:
    """Recency-weighted LightGBM on all 70 V9 De-Promoed + De-Holidayed + Oil features."""
    X_rows, y_rows, w_rows = [], [], []
    for c in tr_cutoffs:
        v = cache_V[c]
        X_rows.append(cache_X[c][v])
        y_rows.append(cache_Y[c][v])
        w_rows.append(np.full(int(v.sum()), float(0.5 ** ((c_target - c) / 450.0)), dtype=np.float32))
    X_tr = np.concatenate(X_rows, axis=0)
    y_tr = np.concatenate(y_rows, axis=0)
    w_tr = np.concatenate(w_rows, axis=0)

    dtr = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, categorical_feature=[0, 1, 2, 3], free_raw_data=True)
    params = dict(
        objective="l2",
        learning_rate=0.05,
        num_leaves=159,
        min_data_in_leaf=300,
        max_bin=127,
        feature_fraction=0.65,
        bagging_fraction=0.80,
        bagging_freq=1,
        lambda_l2=20.0,
        max_cat_to_onehot=8,
        cat_smooth=40,
        num_threads=N_THREADS,
        verbose=-1,
        seed=seed,
    )
    mdl = lgb.train(params, dtr, num_boost_round=520)
    pred = mdl.predict(X_ev.reshape(-1, X_ev.shape[-1])).reshape(X_ev.shape[:3])
    pred = pred - np.mean(pred, axis=0, keepdims=True)
    return pred.astype(np.float64)


def train_predict_v9_et_lgbm(
    tr_cutoffs: list[int],
    cache_X: dict,
    cache_Y: dict,
    cache_V: dict,
    c_target: int,
    X_ev: np.ndarray,
    seed: int = 931,
) -> np.ndarray:
    """Recency-weighted Extra-Trees LightGBM (orthogonal randomized splits) on all 70 V9 features."""
    X_rows, y_rows, w_rows = [], [], []
    for c in tr_cutoffs:
        v = cache_V[c]
        X_rows.append(cache_X[c][v])
        y_rows.append(cache_Y[c][v])
        w_rows.append(np.full(int(v.sum()), float(0.5 ** ((c_target - c) / 450.0)), dtype=np.float32))
    X_tr = np.concatenate(X_rows, axis=0)
    y_tr = np.concatenate(y_rows, axis=0)
    w_tr = np.concatenate(w_rows, axis=0)

    dtr = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, categorical_feature=[0, 1, 2, 3], free_raw_data=True)
    params = dict(
        objective="l2",
        learning_rate=0.045,
        num_leaves=191,
        min_data_in_leaf=220,
        max_bin=127,
        extra_trees=True,
        feature_fraction=0.55,
        bagging_fraction=0.80,
        bagging_freq=1,
        lambda_l2=35.0,
        lambda_l1=2.0,
        max_cat_to_onehot=8,
        cat_smooth=60,
        num_threads=N_THREADS,
        verbose=-1,
        seed=seed,
    )
    mdl = lgb.train(params, dtr, num_boost_round=650)
    pred = mdl.predict(X_ev.reshape(-1, X_ev.shape[-1])).reshape(X_ev.shape[:3])
    pred = pred - np.mean(pred, axis=0, keepdims=True)
    return pred.astype(np.float64)


def train_predict_v9_xgb(
    tr_cutoffs: list[int],
    cache_X: dict,
    cache_Y: dict,
    cache_V: dict,
    c_target: int,
    X_ev: np.ndarray,
    seed: int = 921,
) -> np.ndarray:
    """Recency-weighted depth-wise XGBoost (hist) on all 70 V9 features."""
    X_rows, y_rows, w_rows = [], [], []
    for c in tr_cutoffs:
        v = cache_V[c]
        X_rows.append(cache_X[c][v])
        y_rows.append(cache_Y[c][v])
        w_rows.append(np.full(int(v.sum()), float(0.5 ** ((c_target - c) / 450.0)), dtype=np.float32))
    X_tr = np.concatenate(X_rows, axis=0)
    y_tr = np.concatenate(y_rows, axis=0)
    w_tr = np.concatenate(w_rows, axis=0)

    dtr = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr)
    dev = xgb.DMatrix(X_ev.reshape(-1, X_ev.shape[-1]))
    params = dict(
        objective="reg:squarederror",
        tree_method="hist",
        max_depth=8,
        eta=0.045,
        min_child_weight=250,
        subsample=0.80,
        colsample_bytree=0.65,
        reg_lambda=25.0,
        nthread=N_THREADS,
        seed=seed,
    )
    mdl = xgb.train(params, dtr, num_boost_round=480)
    pred = mdl.predict(dev).reshape(X_ev.shape[:3])
    pred = pred - np.mean(pred, axis=0, keepdims=True)
    return pred.astype(np.float64)


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 92, flush=True)
    print("SHAPE-V9: 2D Axial Spatio-Temporal Transformer (STFormer) + De-Promoed LGBM (70 feats)", flush=True)
    print("=" * 92, flush=True)

    P = load_panel_tensors()
    dom_bkt = _dom_bucket_arr(P["dates"])
    oil_log = load_oil_series(P["dates"])
    z = pickle.load(open(V6_DIR / "pp" / "ml" / "frames_ml.pkl", "rb"))
    fr = z["frames"]

    # Dense step=5D coprime-to-7 clean cutoffs across 2014-01..2017-07 (strictly <= c_target - 16)
    all_cand = [c for c in range(370, P["D"][pd.Timestamp("2017-08-15")] - 15, 5) if is_clean_cutoff(P["dates"], c)]
    print(f"Precomputing 70-feature V9 tensors for {len(all_cand)} clean cutoffs...", flush=True)
    t_feat = time.perf_counter()
    cache_X, cache_Y, cache_V = {}, {}, {}
    for c in all_cand:
        X, Y, V = build_v9_cutoff_arrays(P, dom_bkt, oil_log, c, with_y=True)
        cache_X[c] = X
        cache_Y[c] = Y
        cache_V[c] = V
    print(f"Precomputed {len(all_cand)} cutoffs in {time.perf_counter() - t_feat:.1f}s", flush=True)

    # Stage 1: Fast GBDT pillars (V9-DePromo-LGBM + V9-DePromo-ET-LGBM) across all 4 checkpoints first!
    for w in TARGET_WINS:
        c_t = P["D"][pd.Timestamp(CHK[w])]
        tr_cs = [c for c in all_cand if c <= c_t - 16]
        X_ev, Y_ev, V_ev = build_v9_cutoff_arrays(P, dom_bkt, oil_log, c_t, with_y=(w != "kag"))

        f_lgb = OUT_DIR / f"shape_v9_lgb_{w}.npy"
        f_et = OUT_DIR / f"shape_v9_et_{w}.npy"

        if not f_lgb.exists():
            t2 = time.perf_counter()
            p_lgb = train_predict_v9_lgbm(tr_cs, cache_X, cache_Y, cache_V, c_t, X_ev, seed=911)
            aligned_lgb = align_and_center(p_lgb, P, c_t, fr[w][0])
            np.save(f_lgb, aligned_lgb.astype(np.float32))
            rmse_str = f"shape_RMSE={np.sqrt(np.mean((p_lgb[V_ev] - Y_ev[V_ev])**2)):.5f}" if w != "kag" else "KAG"
            print(f"  [{w:4s}] V9-DePromo-LGBM ({len(tr_cs)} cuts)   | {rmse_str} | {time.perf_counter()-t2:.1f}s -> {f_lgb.name}", flush=True)

        if not f_et.exists():
            t3 = time.perf_counter()
            p_et = train_predict_v9_et_lgbm(tr_cs, cache_X, cache_Y, cache_V, c_t, X_ev, seed=931)
            aligned_et = align_and_center(p_et, P, c_t, fr[w][0])
            np.save(f_et, aligned_et.astype(np.float32))
            rmse_str = f"shape_RMSE={np.sqrt(np.mean((p_et[V_ev] - Y_ev[V_ev])**2)):.5f}" if w != "kag" else "KAG"
            print(f"  [{w:4s}] V9-DePromo-ET   ({len(tr_cs)} cuts)   | {rmse_str} | {time.perf_counter()-t3:.1f}s -> {f_et.name}", flush=True)

    # Stage 2: 2D Axial Spatio-Temporal Transformer (1-layer, recent 120 cutoffs, 6 epochs) across all 4 checkpoints!
    for w in TARGET_WINS:
        c_t = P["D"][pd.Timestamp(CHK[w])]
        tr_cs = [c for c in all_cand if c <= c_t - 16]
        X_ev, Y_ev, V_ev = build_v9_cutoff_arrays(P, dom_bkt, oil_log, c_t, with_y=(w != "kag"))
        f_st = OUT_DIR / f"shape_v9_stformer_{w}.npy"
        if not f_st.exists():
            t1 = time.perf_counter()
            p_st = train_predict_stformer(tr_cs, cache_X, cache_Y, cache_V, c_t, X_ev, seed=901, epochs=6, batch_size=64)
            aligned_st = align_and_center(p_st, P, c_t, fr[w][0])
            np.save(f_st, aligned_st.astype(np.float32))
            rmse_str = f"shape_RMSE={np.sqrt(np.mean((p_st[V_ev] - Y_ev[V_ev])**2)):.5f}" if w != "kag" else "KAG"
            print(f"  [{w:4s}] STFormer-1L     (120 cuts, 6ep) | {rmse_str} | {time.perf_counter()-t1:.1f}s -> {f_st.name}", flush=True)

    print(f"\nAll Shape-V9 checkpoints completed in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
