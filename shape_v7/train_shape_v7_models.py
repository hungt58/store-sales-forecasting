"""Multi-Architecture Standalone Within-Series Shape Super-Models (`Shape-V7`).

Trains 4 strictly leak-free standalone models predicting `y = L[t] - mean_16d(L[T])`
at each of the 9 checkpoints (p16c, p16a, p16b, p17h2, p17h1, val1, val2, test, kag):
  0. `s2_orig`  : Exact V6b `shape2.py` baseline (16 threads) for apple-to-apple comparison
  1. `v7_lgb`   : Upgraded ShapeV7-LGBM (step=5D coprime-to-7 cutoffs, clean non-EQ/NY, 46 rich features)
  2. `v7_xgb`   : Upgraded ShapeV7-XGB (`hist`, depth=8, different tree topology & splits)
  3. `v7_nn`    : ShapeNet-2D (PyTorch panel residual net over (16, 54, 33) with temporal Conv1D,
                  cross-store & cross-family mixing, and exact zero-mean forward projection)

Saves all outputs to `shape_v7/out/shape_<model>_<win>.npy` aligned strictly to `frames_ml.pkl` row order.
Resumable: skips any already-computed checkpoint file.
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
OUT_DIR = ROOT / "shape_v7" / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_THREADS = min(16, os.cpu_count() or 8)
torch.set_num_threads(N_THREADS)

CHK = {
    "p16c":  "2016-07-14",
    "p16a":  "2016-07-30",
    "p16b":  "2016-08-15",
    "p17h2": "2017-04-18",
    "p17h1": "2017-05-30",
    "val1":  "2017-06-28",
    "val2":  "2017-07-14",
    "test":  "2017-07-30",
    "kag":   "2017-08-15",
}
WINS = list(CHK.keys())

FEAT_NAMES = [
    # 0..3 categoricals
    "store", "fam", "stype", "cluster",
    # 4..7 calendar
    "h", "dow", "dom", "to_eom",
    # 8..16 payday & holiday centered
    "payday_c", "dsp", "hn_c", "hn_m1_c", "hn_p1_c", "hl_c", "hl_m1_c", "hl_p1_c", "hb_c",
    # 17..27 multi-scale historical DOW profiles
    "p4", "p8", "p16", "p26", "p52", "p8_med", "ps8", "ps26", "pf8", "pf26", "pc8",
    # 28..30 transactions shape
    "tx_p8", "tx_p26", "tx_ly_c",
    # 31..33 prior-year shapes (exact weekday -364/-728 + exact DOM -365)
    "ly_c", "ly2_c", "ly_dom_c",
    # 34..40 future promo centered & context
    "pr_c", "pr_m1_c", "pr_p1_c", "pr_store_c", "pr_fam_c", "pr_jump", "pr_anom",
    # 41..45 series state & trend
    "tr1", "tr2", "m28", "z28", "pr_abs",
]
CAT_COLS = ["store", "fam", "stype", "cluster"]
NN_CONT_IDX = list(range(6, len(FEAT_NAMES)))  # dom..pr_abs (40 continuous features; store/fam/stype/cluster/h/dow embedded)


def load_panel_tensors():
    t0 = time.perf_counter()
    data_dir = ROOT / "data"
    tr = pd.read_csv(data_dir / "train.csv", parse_dates=["date"], usecols=["date", "store_nbr", "family", "sales", "onpromotion"])
    te = pd.read_csv(data_dir / "test.csv", parse_dates=["date"], usecols=["date", "store_nbr", "family", "onpromotion"])
    st = pd.read_csv(data_dir / "stores.csv").sort_values("store_nbr").reset_index(drop=True)
    hol = pd.read_csv(data_dir / "holidays_events.csv", parse_dates=["date"])
    tx = pd.read_csv(data_dir / "transactions.csv", parse_dates=["date"])

    dates = pd.date_range("2013-01-01", "2017-08-31")
    D = {d: i for i, d in enumerate(dates)}
    S = sorted(tr["store_nbr"].unique())
    F = sorted(tr["family"].unique())
    si = {s: i for i, s in enumerate(S)}
    fi = {f: i for i, f in enumerate(F)}
    T_len, nS, nF = len(dates), len(S), len(F)

    L = np.full((T_len, nS, nF), np.nan, dtype=np.float32)
    P = np.zeros((T_len, nS, nF), dtype=np.float32)
    for d_ in (tr, te):
        ix = (d_["date"].map(D).to_numpy(), d_["store_nbr"].map(si).to_numpy(), d_["family"].map(fi).to_numpy())
        P[ix] = d_["onpromotion"].to_numpy(dtype=np.float32)
        if "sales" in d_.columns:
            L[ix] = np.log1p(np.clip(d_["sales"].to_numpy(dtype=np.float32), 0.0, None))
    LP = np.log1p(P)
    LP_S = np.log1p(P.sum(axis=2)).astype(np.float32)  # (T, nS)
    LP_F = LP.mean(axis=1).astype(np.float32)          # (T, nF)

    TX = np.full((T_len, nS), np.nan, dtype=np.float32)
    TX[tx["date"].map(D).to_numpy(), tx["store_nbr"].map(si).to_numpy()] = np.log1p(
        np.clip(tx["transactions"].to_numpy(dtype=np.float32), 0.0, None)
    )

    OPEN = np.nansum(np.expm1(np.nan_to_num(L, nan=0.0)), axis=2) > 0.0  # (T, nS)
    AS = np.nanmean(L, axis=2).astype(np.float32)
    AS[~OPEN] = np.nan
    L_open = np.where(OPEN[:, :, None], L, np.nan)
    AF = np.nanmean(L_open, axis=1).astype(np.float32)  # (T, nF)

    # Store metadata & cluster-family tensor
    st_idx = st.set_index("store_nbr").loc[S]
    type_codes = pd.Categorical(st_idx["type"]).codes.astype(np.int32)
    clus_vals = (st_idx["cluster"].to_numpy(dtype=np.int32) - 1)  # 0..16
    nC = int(clus_vals.max()) + 1
    AC = np.full((T_len, nC, nF), np.nan, dtype=np.float32)
    for c_id in range(nC):
        ms = clus_vals == c_id
        if ms.any():
            AC[:, c_id, :] = np.nanmean(L_open[:, ms, :], axis=1)

    # Holidays: National, Local/Regional, Bridge/Additional (non-transferred, non-Work Day)
    h_act = hol[(hol["transferred"] == False) & (hol["type"] != "Work Day")]
    HN = np.zeros(T_len, dtype=np.float32)
    HL = np.zeros((T_len, nS), dtype=np.float32)
    HB = np.zeros(T_len, dtype=np.float32)
    for _, r in h_act.iterrows():
        if r["date"] not in D:
            continue
        di = D[r["date"]]
        if r["type"] in ("Bridge", "Additional"):
            HB[di] = 1.0
        if r["locale"] == "National":
            HN[di] = 1.0
        else:
            m = (st_idx["city"] == r["locale_name"]) | (st_idx["state"] == r["locale_name"])
            for s_pos in np.where(m.to_numpy())[0]:
                HL[di, s_pos] = 1.0

    # Payday & days-since-payday
    dom = dates.day.to_numpy(dtype=np.int32)
    dim = dates.days_in_month.to_numpy(dtype=np.int32)
    dow = dates.dayofweek.to_numpy(dtype=np.int32)
    to_eom = (dim - dom).astype(np.float32)
    PD = (np.isin(dom, [1, 15, 16]) | (dom == dim)).astype(np.float32)
    DSP = np.where(dom >= 15, dom - 15, dom).astype(np.float32)

    print(f"[DATA] Loaded full (T={T_len}, S={nS}, F={nF}) tensors in {time.perf_counter()-t0:.1f}s", flush=True)
    return dict(
        dates=dates, D=D, S=S, F=F, nS=nS, nF=nF,
        L=L, LP=LP, LP_S=LP_S, LP_F=LP_F, TX=TX, OPEN=OPEN,
        AS=AS, AF=AF, AC=AC, type_codes=type_codes, clus_vals=clus_vals,
        HN=HN, HL=HL, HB=HB, dom=dom, dow=dow, to_eom=to_eom, PD=PD, DSP=DSP,
    )


def _prof_mean(A: np.ndarray, c: int, T: np.ndarray, weeks: int) -> np.ndarray:
    """Centered same-DOW mean profile for all 16 target days T=[c+1..c+16], strictly <= c."""
    base_mean = np.nanmean(A[c - 7 * weeks + 1 : c + 1], axis=0)
    out = np.empty((len(T),) + A.shape[1:], dtype=np.float32)
    for i, t in enumerate(T):
        h = int(t - c)
        same = [t - 7 * (-(-h // 7) + k) for k in range(weeks)]
        out[i] = np.nanmean(A[same], axis=0) - base_mean
    return out


def _prof_med(A: np.ndarray, c: int, T: np.ndarray, weeks: int) -> np.ndarray:
    """Centered same-DOW median profile (robust to single holiday outliers), strictly <= c."""
    base_med = np.nanmedian(A[c - 7 * weeks + 1 : c + 1], axis=0)
    out = np.empty((len(T),) + A.shape[1:], dtype=np.float32)
    for i, t in enumerate(T):
        h = int(t - c)
        same = [t - 7 * (-(-h // 7) + k) for k in range(weeks)]
        out[i] = np.nanmedian(A[same], axis=0) - base_med
    return out


def _same_dow_raw(A: np.ndarray, c: int, T: np.ndarray, weeks: int) -> np.ndarray:
    out = np.empty((len(T),) + A.shape[1:], dtype=np.float32)
    for i, t in enumerate(T):
        h = int(t - c)
        same = [t - 7 * (-(-h // 7) + k) for k in range(weeks)]
        out[i] = np.nanmean(A[same], axis=0)
    return out


def build_cutoff_arrays(P: dict, c: int, with_y: bool = True) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Vectorized (16, nS, nF, n_feat) float32 feature tensor for cutoff index c."""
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
    lp28 = np.mean(LP[c - 27 : c + 1], axis=0)

    def cen16(a: np.ndarray) -> np.ndarray:
        return (a - np.nanmean(a, axis=0, keepdims=True)).astype(np.float32)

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

    # 8..16 payday & holiday centered (with lead/lag t-1, t+1)
    Tm1 = np.clip(T - 1, 0, T_len - 1)
    Tp1 = np.clip(T + 1, 0, T_len - 1)
    X[:, :, :, 8] = cen16(P["PD"][T])[:, None, None]
    X[:, :, :, 9] = P["DSP"][T][:, None, None]
    X[:, :, :, 10] = cen16(HN[T])[:, None, None]
    X[:, :, :, 11] = cen16(HN[Tm1])[:, None, None]
    X[:, :, :, 12] = cen16(HN[Tp1])[:, None, None]
    X[:, :, :, 13] = cen16(HL[T])[:, :, None]
    X[:, :, :, 14] = cen16(HL[Tm1])[:, :, None]
    X[:, :, :, 15] = cen16(HL[Tp1])[:, :, None]
    X[:, :, :, 16] = cen16(HB[T])[:, None, None]

    # 17..27 multi-scale historical DOW profiles
    X[:, :, :, 17] = _prof_mean(L, c, T, 4)
    X[:, :, :, 18] = _prof_mean(L, c, T, 8)
    X[:, :, :, 19] = _prof_mean(L, c, T, 16)
    X[:, :, :, 20] = _prof_mean(L, c, T, 26)
    X[:, :, :, 21] = _prof_mean(L, c, T, 52)
    X[:, :, :, 22] = _prof_med(L, c, T, 8)
    X[:, :, :, 23] = _prof_mean(AS, c, T, 8)[:, :, None]
    X[:, :, :, 24] = _prof_mean(AS, c, T, 26)[:, :, None]
    X[:, :, :, 25] = _prof_mean(AF, c, T, 8)[:, None, :]
    X[:, :, :, 26] = _prof_mean(AF, c, T, 26)[:, None, :]
    pc8 = _prof_mean(AC, c, T, 8)  # (H, nC, nF)
    X[:, :, :, 27] = pc8[:, P["clus_vals"], :]

    # 28..30 transactions shape
    X[:, :, :, 28] = _prof_mean(TX, c, T, 8)[:, :, None]
    X[:, :, :, 29] = _prof_mean(TX, c, T, 26)[:, :, None]
    X[:, :, :, 30] = cen16(TX[T - 364])[:, :, None]

    # 31..33 prior-year shapes
    X[:, :, :, 31] = cen16(L[T - 364])
    if c - 728 > 0:
        X[:, :, :, 32] = cen16(L[T - 728])
    else:
        X[:, :, :, 32] = np.nan
    X[:, :, :, 33] = cen16(L[T - 365])

    # 34..40 future promo centered & context
    X[:, :, :, 34] = cen16(LP[T])
    X[:, :, :, 35] = cen16(LP[Tm1])
    X[:, :, :, 36] = cen16(LP[Tp1])
    X[:, :, :, 37] = cen16(LP_S[T])[:, :, None]
    X[:, :, :, 38] = cen16(LP_F[T])[:, None, :]
    X[:, :, :, 39] = (LP[T] - lp28[None, :, :]).astype(np.float32)
    X[:, :, :, 40] = (LP[T] - _same_dow_raw(LP, c, T, 4)).astype(np.float32)

    # 41..45 series state & trend
    X[:, :, :, 41] = ((m7 - m28)[None, :, :] * h_slope).astype(np.float32)
    X[:, :, :, 42] = ((m14 - m56)[None, :, :] * h_slope).astype(np.float32)
    X[:, :, :, 43] = m28[None, :, :]
    X[:, :, :, 44] = z28[None, :, :]
    X[:, :, :, 45] = LP[T]

    ok_s = OPEN[c - 27 : c + 1].mean(axis=0) > 0.90  # (nS,)
    if with_y:
        ok_s = ok_s & (OPEN[T].mean(axis=0) > 0.99)
        y = cen16(L[T])  # (H, nS, nF)
    else:
        y = None
    ok = np.broadcast_to(ok_s[None, :, None], (H, nS, nF)).copy()
    if with_y:
        ok &= np.isfinite(y)
    return X, y, ok


def is_clean_cutoff(dates: pd.DatetimeIndex, k: int) -> bool:
    """Exclude target windows overlapping Dec 24..Jan 2 closures or April 2016 earthquake."""
    win_dates = dates[k + 1 : k + 17]
    # Dec 24..Jan 2
    if ((win_dates.month == 12) & (win_dates.day >= 24)).any():
        return False
    if ((win_dates.month == 1) & (win_dates.day <= 2)).any():
        return False
    # 2016 earthquake shock window
    if ((win_dates >= "2016-04-16") & (win_dates <= "2016-05-05")).any():
        return False
    return True


def align_and_center(pred_hsf: np.ndarray, P: dict, c: int, f_win: pd.DataFrame) -> np.ndarray:
    """Map (16, nS, nF) predictions to exact frames_ml row order and zero-center per (store, family)."""
    nS, nF = P["nS"], P["nF"]
    T_dates = P["dates"][c + 1 : c + 17]
    d_map = {d: i for i, d in enumerate(T_dates)}
    s_map = {s: i for i, s in enumerate(P["S"])}
    f_map = {f: i for i, f in enumerate(P["F"])}
    di = f_win["date"].map(d_map).to_numpy()
    si = f_win["store_nbr"].map(s_map).to_numpy()
    fi = f_win["family"].map(f_map).to_numpy()
    vals = pred_hsf[di, si, fi].astype(np.float64)
    vals = vals - pd.Series(vals).groupby([f_win["store_nbr"].to_numpy(), f_win["family"].to_numpy()]).transform("mean").to_numpy()
    return vals


# =============================================================================
# Pillar 3: ShapeNet-2D (PyTorch Panel Residual Shape Net with exact Zero-Mean)
# =============================================================================
class ShapeBlock2D(nn.Module):
    def __init__(self, d: int, dropout: float = 0.10):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.t_conv = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=4)
        self.s_proj = nn.Linear(d, d)
        self.f_proj = nn.Linear(d, d)
        self.mix = nn.Linear(3 * d, d)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, S, F, d)
        B, H, S, F, d = x.shape
        h = self.norm1(x)
        # Temporal Conv1D along H per (B, S, F)
        ht = h.permute(0, 2, 3, 4, 1).reshape(B * S * F, d, H)
        ht = self.t_conv(ht).reshape(B, S, F, d, H).permute(0, 4, 1, 2, 3)
        # Cross-family pooling per (B, H, S)
        hf = self.f_proj(h.mean(dim=3, keepdim=True)).expand(-1, -1, -1, F, -1)
        # Cross-store pooling per (B, H, F)
        hs = self.s_proj(h.mean(dim=2, keepdim=True)).expand(-1, -1, S, -1, -1)
        x = x + self.drop(self.mix(torch.cat([ht, hf, hs], dim=-1)))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class ShapeNet2D(nn.Module):
    def __init__(self, c_in: int, n_stores: int = 54, n_fams: int = 33, d: int = 40):
        super().__init__()
        self.s_emb = nn.Embedding(n_stores, 10)
        self.f_emb = nn.Embedding(n_fams, 10)
        self.t_emb = nn.Embedding(5, 4)
        self.c_emb = nn.Embedding(17, 6)
        self.h_emb = nn.Embedding(16, 6)
        self.dow_emb = nn.Embedding(7, 6)
        self.in_proj = nn.Linear(c_in + 42, d)
        self.blk1 = ShapeBlock2D(d, dropout=0.10)
        self.blk2 = ShapeBlock2D(d, dropout=0.10)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        # Direct linear skip from key historical & promo features for fast stable convergence
        self.skip = nn.Linear(c_in, 1)

    def forward(
        self,
        x_cont: torch.Tensor,  # (B, H, S, F, C)
        s_idx: torch.Tensor,   # (S,)
        f_idx: torch.Tensor,   # (F,)
        t_idx: torch.Tensor,   # (S,)
        c_idx: torch.Tensor,   # (S,)
        h_idx: torch.Tensor,   # (H,)
        dow_idx: torch.Tensor, # (B, H)
    ) -> torch.Tensor:
        B, H, S, F, _ = x_cont.shape
        es = self.s_emb(s_idx).view(1, 1, S, 1, -1).expand(B, H, S, F, -1)
        ef = self.f_emb(f_idx).view(1, 1, 1, F, -1).expand(B, H, S, F, -1)
        et = self.t_emb(t_idx).view(1, 1, S, 1, -1).expand(B, H, S, F, -1)
        ec = self.c_emb(c_idx).view(1, 1, S, 1, -1).expand(B, H, S, F, -1)
        eh = self.h_emb(h_idx).view(1, H, 1, 1, -1).expand(B, H, S, F, -1)
        ed = self.dow_emb(dow_idx).view(B, H, 1, 1, -1).expand(B, H, S, F, -1)
        h = self.in_proj(torch.cat([x_cont, es, ef, et, ec, eh, ed], dim=-1))
        h = self.blk1(h)
        h = self.blk2(h)
        raw = self.head(h).squeeze(-1) + self.skip(x_cont).squeeze(-1)
        # Exact zero-mean projection along horizon dim=1
        return raw - raw.mean(dim=1, keepdim=True)


def train_predict_shapenet(
    X_tr: np.ndarray,   # (N, 16, 54, 33, n_feat)
    y_tr: np.ndarray,   # (N, 16, 54, 33)
    ok_tr: np.ndarray,  # (N, 16, 54, 33)
    X_ev: np.ndarray,   # (16, 54, 33, n_feat)
    P: dict,
    seeds: tuple[int, ...] = (101, 202),
    epochs: int = 24,
    batch_size: int = 16,
) -> np.ndarray:
    xc_tr = X_tr[:, :, :, :, NN_CONT_IDX].copy()
    xc_ev = X_ev[:, :, :, NN_CONT_IDX].copy()
    dow_tr = X_tr[:, :, 0, 0, 5].astype(np.int64)  # (N, 16)
    dow_ev = X_ev[:, 0, 0, 5].astype(np.int64)[None, :]  # (1, 16)

    # Standardize continuous features strictly using training stats
    flat = xc_tr[ok_tr]
    mu = np.nanmean(flat, axis=0).astype(np.float32)
    sd = np.nanstd(flat, axis=0).astype(np.float32)
    sd = np.where(sd < 1e-5, 1.0, sd)
    xc_tr = np.clip(np.nan_to_num((xc_tr - mu) / sd, nan=0.0), -6.0, 6.0)
    xc_ev = np.clip(np.nan_to_num((xc_ev - mu) / sd, nan=0.0), -6.0, 6.0)
    y_tr_c = np.nan_to_num(y_tr, nan=0.0).astype(np.float32)
    ok_f = ok_tr.astype(np.float32)

    s_idx = torch.arange(P["nS"], dtype=torch.long)
    f_idx = torch.arange(P["nF"], dtype=torch.long)
    t_idx = torch.tensor(P["type_codes"], dtype=torch.long)
    c_idx = torch.tensor(P["clus_vals"], dtype=torch.long)
    h_idx = torch.arange(16, dtype=torch.long)
    x_ev_t = torch.from_numpy(xc_ev[None, ...])
    dow_ev_t = torch.from_numpy(dow_ev)

    N = len(xc_tr)
    preds = np.zeros((16, P["nS"], P["nF"]), dtype=np.float64)
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = ShapeNet2D(c_in=len(NN_CONT_IDX), n_stores=P["nS"], n_fams=P["nF"], d=32)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
        steps_per_ep = max(1, (N + batch_size - 1) // batch_size)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3.5e-3, epochs=epochs, steps_per_epoch=steps_per_ep)
        model.train()
        for ep in range(epochs):
            perm = np.random.permutation(N)
            for i in range(0, N, batch_size):
                idx = perm[i : i + batch_size]
                xb = torch.from_numpy(xc_tr[idx])
                yb = torch.from_numpy(y_tr_c[idx])
                mb = torch.from_numpy(ok_f[idx])
                db = torch.from_numpy(dow_tr[idx])
                pred = model(xb, s_idx, f_idx, t_idx, c_idx, h_idx, db)
                loss = ((pred - yb) ** 2 * mb).sum() / mb.sum().clamp_min(1.0)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
        model.eval()
        with torch.no_grad():
            p_ev = model(x_ev_t, s_idx, f_idx, t_idx, c_idx, h_idx, dow_ev_t).squeeze(0).numpy()
        preds += p_ev / len(seeds)
    return preds


# =============================================================================
# Baseline s2_orig (exact V6b shape2.py with 16 threads for clean benchmark)
# =============================================================================
def run_s2_orig(P: dict, fr: dict):
    need = [w for w in WINS if not (OUT_DIR / f"shape_s2orig_{w}.npy").exists()]
    if not need:
        print("[SKIP] shape_s2orig already cached for all 9 windows.", flush=True)
        return
    t0 = time.perf_counter()
    L, LP, HN, HL, OPEN = P["L"], P["LP"], P["HN"], P["HL"], P["OPEN"]
    AS, AF, dates, D = P["AS"], P["AF"], P["dates"], P["D"]
    nS, nF = P["nS"], P["nF"]

    def s2_arrays(c: int, with_y: bool = True):
        H = 16
        T = np.arange(c + 1, c + 17)
        m7 = np.nanmean(L[c - 6 : c + 1], 0)
        m14 = np.nanmean(L[c - 13 : c + 1], 0)
        m28 = np.nanmean(L[c - 27 : c + 1], 0)
        m56 = np.nanmean(L[c - 55 : c + 1], 0)
        z28 = np.nanmean(L[c - 27 : c + 1] == 0, 0).astype(np.float32)
        lyw = np.nanmean(L[T - 364], 0)
        ly2w = np.nanmean(L[T - 728], 0) if c - 728 > 0 else np.full((nS, nF), np.nan, np.float32)
        lpm = LP[T].mean(0)
        hnm = HN[T].mean()
        hlm = HL[T].mean(0)
        h_vec = np.arange(1, 17, dtype=np.float32)
        hs = ((h_vec - 8.5) / 8.0)[:, None, None]
        X = np.empty((H, nS, nF, 22), dtype=np.float32)
        X[:, :, :, 0] = np.arange(nS, dtype=np.float32)[None, :, None]
        X[:, :, :, 1] = np.arange(nF, dtype=np.float32)[None, None, :]
        X[:, :, :, 2] = h_vec[:, None, None]
        X[:, :, :, 3] = P["dow"][T].astype(np.float32)[:, None, None]
        X[:, :, :, 4] = P["dom"][T].astype(np.float32)[:, None, None]
        X[:, :, :, 5] = P["to_eom"][T][:, None, None]
        X[:, :, :, 6] = (HN[T] - hnm)[:, None, None]
        X[:, :, :, 7] = (HL[T] - hlm)[:, :, None]
        X[:, :, :, 8] = _prof_mean(L, c, T, 4)
        X[:, :, :, 9] = _prof_mean(L, c, T, 8)
        X[:, :, :, 10] = _prof_mean(L, c, T, 26)
        X[:, :, :, 11] = _prof_mean(L, c, T, 52)
        X[:, :, :, 12] = _prof_mean(AS, c, T, 8)[:, :, None]
        X[:, :, :, 13] = _prof_mean(AF, c, T, 8)[:, None, :]
        X[:, :, :, 14] = L[T - 364] - lyw[None, :, :]
        X[:, :, :, 15] = (L[T - 728] - ly2w[None, :, :]) if c - 728 > 0 else np.nan
        X[:, :, :, 16] = LP[T] - lpm[None, :, :]
        X[:, :, :, 17] = LP[T]
        X[:, :, :, 18] = (m7 - m28)[None, :, :] * hs
        X[:, :, :, 19] = (m14 - m56)[None, :, :] * hs
        X[:, :, :, 20] = m28[None, :, :]
        X[:, :, :, 21] = z28[None, :, :]
        ok_s = OPEN[c - 27 : c + 1].mean(0) > 0.9
        if with_y:
            ok_s = ok_s & (OPEN[T].mean(0) > 0.99)
            y = (L[T] - np.nanmean(L[T], 0, keepdims=True)).astype(np.float32)
        else:
            y = None
        ok = np.broadcast_to(ok_s[None, :, None], (H, nS, nF)).copy()
        if with_y:
            ok &= np.isfinite(y)
        return X, y, ok

    # Precompute all Wednesday cutoffs up to 2017-07-30
    c_max = D[pd.Timestamp("2017-08-15")] - 16
    all_cs = sorted([D[d] for o in ("2014-01-08", "2014-01-15") for d in pd.date_range(o, dates[c_max], freq="14D")])
    X_bank, y_bank, ok_bank = [], [], []
    for k in all_cs:
        xk, yk, okk = s2_arrays(k, with_y=True)
        X_bank.append(xk[okk])
        y_bank.append(yk[okk])
        ok_bank.append(k)
    prm = dict(
        objective="l2", learning_rate=0.05, num_leaves=127, min_data_in_leaf=500,
        feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0,
        verbose=-1, num_threads=N_THREADS, seed=0, max_bin=127,
    )
    for w in need:
        tw = time.perf_counter()
        c_win = D[pd.Timestamp(CHK[w])]
        idx = [i for i, k in enumerate(ok_bank) if k <= c_win - 16]
        X_tr = np.concatenate([X_bank[i] for i in idx], axis=0)
        y_tr = np.concatenate([y_bank[i] for i in idx], axis=0)
        ds = lgb.Dataset(X_tr, y_tr, categorical_feature=[0, 1], free_raw_data=True)
        mdl = lgb.train(prm, ds, num_boost_round=600)
        X_ev, _, _ = s2_arrays(c_win, with_y=False)
        pred = mdl.predict(X_ev.reshape(-1, 22)).reshape(16, nS, nF)
        f_win = fr[w][0].reset_index(drop=True)
        s = align_and_center(pred, P, c_win, f_win)
        np.save(OUT_DIR / f"shape_s2orig_{w}.npy", s)
        # Also copy to V6_DIR/pp/hier/out/shape_s2_<w>.npy if missing
        s2_v6 = V6_DIR / "pp" / "hier" / "out" / f"shape_s2_{w}.npy"
        if not s2_v6.exists():
            np.save(s2_v6, s)
        msg = ""
        if w != "kag":
            m = f_win["clean"].to_numpy()
            yc = f_win["ly"].to_numpy() - f_win.groupby(["store_nbr", "family"])["ly"].transform("mean").to_numpy()
            msg = f" | shape_RMSE={np.sqrt(np.mean((yc[m] - s[m])**2)):.5f}"
        print(f"  [s2_orig] {w:5s} n={len(y_tr):,} ({time.perf_counter()-tw:.1f}s){msg}", flush=True)
        del X_tr, y_tr, ds, mdl
    del X_bank, y_bank
    gc.collect()
    print(f"[s2_orig] Done in {time.perf_counter()-t0:.1f}s\n", flush=True)


def main():
    t_all = time.perf_counter()
    fr = pickle.load(open(V6_DIR / "pp" / "ml" / "frames_ml.pkl", "rb"))["frames"]
    P = load_panel_tensors()

    # 0. Fast 16-thread baseline s2_orig for exact comparison
    run_s2_orig(P, fr)

    # Check which V7 models still need training
    models_needed = {
        m: [w for w in WINS if not (OUT_DIR / f"shape_{m}_{w}.npy").exists()]
        for m in ("v7_lgb", "v7_xgb", "v7_nn")
    }
    if not any(models_needed.values()):
        print("[SKIP] All Shape-V7 models already cached!", flush=True)
        return

    # 1. Precompute ALL clean step=8D cutoffs ONCE into compact float32 bank (~0.8 GB)
    # Note: gcd(8, 7) = 1 so step=8D cycles uniformly through ALL 7 days of the week & all DOMs!
    t_b = time.perf_counter()
    dates, D = P["dates"], P["D"]
    c_max = D[pd.Timestamp("2017-08-15")] - 16
    raw_cs = [D[d] for d in pd.date_range("2014-01-08", dates[c_max], freq="8D")]
    clean_cs = [k for k in raw_cs if is_clean_cutoff(dates, k)]
    n_cut = len(clean_cs)
    nF_in = len(FEAT_NAMES)
    print(f"[BANK] Building {n_cut} clean step=8D cutoffs (excluded {len(raw_cs)-n_cut} EQ/NY windows)...", flush=True)

    X_bank = np.empty((n_cut, 16, P["nS"], P["nF"], nF_in), dtype=np.float32)
    y_bank = np.empty((n_cut, 16, P["nS"], P["nF"]), dtype=np.float32)
    ok_bank = np.empty((n_cut, 16, P["nS"], P["nF"]), dtype=bool)
    cut_arr = np.array(clean_cs, dtype=np.int32)
    for i, k in enumerate(clean_cs):
        X_bank[i], y_bank[i], ok_bank[i] = build_cutoff_arrays(P, k, with_y=True)
    print(f"[BANK] Ready in {time.perf_counter()-t_b:.1f}s | X_bank={X_bank.nbytes/1e9:.2f} GB", flush=True)

    # Precompute eval feature tensors for all 9 checkpoints
    X_evals = {w: build_cutoff_arrays(P, D[pd.Timestamp(CHK[w])], with_y=False)[0] for w in WINS}

    # 2. Pillar A: ShapeV7-LGBM (16 threads, step=8D coprime-to-7, 46 features)
    if models_needed["v7_lgb"]:
        print("\n=== Pillar A: ShapeV7-LGBM (step=8D, 46 features, 16 threads) ===", flush=True)
        t_p = time.perf_counter()
        for w in models_needed["v7_lgb"]:
            tw = time.perf_counter()
            c_win = D[pd.Timestamp(CHK[w])]
            sel = np.where(cut_arr <= c_win - 16)[0]
            X_tr = X_bank[sel][ok_bank[sel]]
            y_tr = y_bank[sel][ok_bank[sel]]
            X_ev_flat = X_evals[w].reshape(-1, nF_in)
            prm = dict(
                objective="l2", learning_rate=0.055, num_leaves=127, min_data_in_leaf=500,
                feature_fraction=0.65, bagging_fraction=0.75, bagging_freq=5, lambda_l2=15.0,
                verbose=-1, num_threads=N_THREADS, seed=101, max_bin=127,
            )
            ds = lgb.Dataset(X_tr, y_tr, feature_name=FEAT_NAMES, categorical_feature=CAT_COLS, free_raw_data=True)
            mdl = lgb.train(prm, ds, num_boost_round=550)
            pred = mdl.predict(X_ev_flat)
            if w == "kag":
                imp = pd.Series(mdl.feature_importance("gain"), index=FEAT_NAMES).sort_values(ascending=False)
                print("  [Top 15 gain]:", (imp / imp.sum()).round(3).head(15).to_dict(), flush=True)
            del ds, mdl
            f_win = fr[w][0].reset_index(drop=True)
            s = align_and_center(pred.reshape(16, P["nS"], P["nF"]), P, c_win, f_win)
            np.save(OUT_DIR / f"shape_v7_lgb_{w}.npy", s)
            msg = ""
            if w != "kag":
                m = f_win["clean"].to_numpy()
                yc = f_win["ly"].to_numpy() - f_win.groupby(["store_nbr", "family"])["ly"].transform("mean").to_numpy()
                s0 = np.load(OUT_DIR / f"shape_s2orig_{w}.npy")
                msg = f" | shape_RMSE={np.sqrt(np.mean((yc[m]-s[m])**2)):.5f} (vs s2={np.sqrt(np.mean((yc[m]-s0[m])**2)):.5f})"
            print(f"  [v7_lgb] {w:5s} n={len(y_tr):,} ({time.perf_counter()-tw:.1f}s){msg}", flush=True)
            del X_tr, y_tr
            gc.collect()
        print(f"[v7_lgb] Done in {time.perf_counter()-t_p:.1f}s", flush=True)

    # 3. Pillar B: ShapeV7-XGB (hist depth=7, step=8D, 46 features, 16 threads)
    if models_needed["v7_xgb"]:
        print("\n=== Pillar B: ShapeV7-XGB (hist depth=7, step=8D, 46 features, 16 threads) ===", flush=True)
        t_p = time.perf_counter()
        for w in models_needed["v7_xgb"]:
            tw = time.perf_counter()
            c_win = D[pd.Timestamp(CHK[w])]
            sel = np.where(cut_arr <= c_win - 16)[0]
            X_tr = X_bank[sel][ok_bank[sel]]
            y_tr = y_bank[sel][ok_bank[sel]]
            X_ev_flat = X_evals[w].reshape(-1, nF_in)
            ftypes = ["c" if c_ in CAT_COLS else "q" for c_ in FEAT_NAMES]
            dtr = xgb.DMatrix(X_tr, label=y_tr, feature_names=FEAT_NAMES, feature_types=ftypes, enable_categorical=True)
            dev = xgb.DMatrix(X_ev_flat, feature_names=FEAT_NAMES, feature_types=ftypes, enable_categorical=True)
            prm = dict(
                objective="reg:squarederror", tree_method="hist", max_depth=7, learning_rate=0.06,
                min_child_weight=500, subsample=0.75, colsample_bytree=0.65, reg_lambda=20.0,
                max_bin=128, max_cat_to_onehot=8, nthread=N_THREADS, seed=701,
            )
            bst = xgb.train(prm, dtr, num_boost_round=450)
            pred = bst.predict(dev)
            f_win = fr[w][0].reset_index(drop=True)
            s = align_and_center(pred.reshape(16, P["nS"], P["nF"]), P, c_win, f_win)
            np.save(OUT_DIR / f"shape_v7_xgb_{w}.npy", s)
            msg = ""
            if w != "kag":
                m = f_win["clean"].to_numpy()
                yc = f_win["ly"].to_numpy() - f_win.groupby(["store_nbr", "family"])["ly"].transform("mean").to_numpy()
                s0 = np.load(OUT_DIR / f"shape_s2orig_{w}.npy")
                msg = f" | shape_RMSE={np.sqrt(np.mean((yc[m]-s[m])**2)):.5f} (vs s2={np.sqrt(np.mean((yc[m]-s0[m])**2)):.5f})"
            print(f"  [v7_xgb] {w:5s} n={len(y_tr):,} ({time.perf_counter()-tw:.1f}s){msg}", flush=True)
            del X_tr, y_tr, dtr, dev, bst
            gc.collect()
        print(f"[v7_xgb] Done in {time.perf_counter()-t_p:.1f}s", flush=True)

    # 4. Pillar C: ShapeNet-2D (PyTorch Panel Neural Shape Net)
    if models_needed["v7_nn"]:
        print("\n=== Pillar C: ShapeNet-2D (PyTorch 16x54x33 Panel Net, 16 threads) ===", flush=True)
        t_p = time.perf_counter()
        for w in models_needed["v7_nn"]:
            tw = time.perf_counter()
            c_win = D[pd.Timestamp(CHK[w])]
            sel = np.where(cut_arr <= c_win - 16)[0]
            pred = train_predict_shapenet(X_bank[sel], y_bank[sel], ok_bank[sel], X_evals[w], P, seeds=(101,), epochs=18, batch_size=16)
            f_win = fr[w][0].reset_index(drop=True)
            s = align_and_center(pred, P, c_win, f_win)
            np.save(OUT_DIR / f"shape_v7_nn_{w}.npy", s)
            msg = ""
            if w != "kag":
                m = f_win["clean"].to_numpy()
                yc = f_win["ly"].to_numpy() - f_win.groupby(["store_nbr", "family"])["ly"].transform("mean").to_numpy()
                s0 = np.load(OUT_DIR / f"shape_s2orig_{w}.npy")
                s_ens = (
                    0.45 * np.load(OUT_DIR / f"shape_v7_lgb_{w}.npy")
                    + 0.35 * np.load(OUT_DIR / f"shape_v7_xgb_{w}.npy")
                    + 0.20 * s
                )
                msg = (
                    f" | nn_RMSE={np.sqrt(np.mean((yc[m]-s[m])**2)):.5f} "
                    f"| V7_ENS={np.sqrt(np.mean((yc[m]-s_ens[m])**2)):.5f} "
                    f"(vs s2={np.sqrt(np.mean((yc[m]-s0[m])**2)):.5f})"
                )
            print(f"  [v7_nn ] {w:5s} cutoffs={len(sel):3d} ({time.perf_counter()-tw:.1f}s){msg}", flush=True)
        print(f"[v7_nn] Done in {time.perf_counter()-t_p:.1f}s", flush=True)

    print(f"\n[ALL SHAPE-V7 STANDALONE MODELS DONE in {(time.perf_counter()-t_all)/60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
