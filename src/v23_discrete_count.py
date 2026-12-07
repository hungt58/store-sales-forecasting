"""Sprint v23 Pillar 3: Bayes-Optimal Discrete-Count Distribution Network (`V23_BayesDiscreteCount_MS4`).

Attacks the exact forensic discovery that `sales <= 15` (42% of rows) causes **65–69% of ALL MSE**,
with `sales == 0` alone causing ~19% of MSE (bias +0.245) and `0 < sales <= 3` having RMSLE ~0.54!

100% ORTHOGONAL to `_SuperPanelHistoryV19/V20/V22` in BOTH input features AND probabilistic formulation:
  - Predicts an exact 13-atom Discrete Count PMF:
      * Atom 0:  sales == 0         (v = 0.0)
      * Atom 1:  0 < sales < 0.75   (v = log1p(0.45))
      * Atom 2..11: integer counts k=1..10 (v = log1p(k))
      * Atom 12: tail sales >= 10.5 -> continuous conditional tail head z_tail(X) >= log1p(10.5)
  - Computes the exact Bayes-optimal RMSLE expectation:
      z_hat = sum_{b=0}^{11} p_b(X) * v_b + p_12(X) * z_tail(X)
  - Trained jointly with Direct RMSLE MSE + 13-class Cross-Entropy + 5-threshold Ordinal CDF BCE +
    Conditional Tail MSE + Cross-Family Multi-Head Attention + Cosine Annealing + EMA!
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.cpu_runtime import pin_worker_threads
from src.neural_models import NeuralPanelData, _cumulative, _known_calendar
from src.v22_breakthrough import build_granular_holidays_v22
from train_v14_seq_txoil import _load_oil_series

# Exact bin edges & log1p representative values for the 12 discrete atoms (0..11) + tail (12)
BIN_VALUES = np.array(
    [0.0, np.log1p(0.45)] + [np.log1p(float(k)) for k in range(1, 11)],
    dtype=np.float32,
)
TAIL_FLOOR = float(np.log1p(10.5))


def _sales_to_bin(sales_raw: np.ndarray) -> np.ndarray:
    """Map raw non-negative sales to discrete atom index in {0..12}."""
    b = np.full(sales_raw.shape, 12, dtype=np.int64)
    b[sales_raw < 10.5] = 11
    for k in range(9, 0, -1):
        b[sales_raw < (k + 0.5)] = k + 1
    b[sales_raw < 0.75] = 1
    b[sales_raw <= 1e-6] = 0
    return b


class _DiscreteCountPanelV23:
    """Self-contained 4-year multi-window + empirical-CDF panel builder (ZERO _SuperPanelHistory code!)."""

    def __init__(self, panel: NeuralPanelData, data_dir: Path, full_tx: np.ndarray):
        self.T = panel.cutoff
        self.H = panel.horizon
        self.S = panel.n_stores
        self.F = panel.n_families
        self.end = self.T + self.H

        sales_raw = np.clip(panel.sales[: self.T].reshape(self.T, self.S, self.F), 0.0, None).astype(np.float32)
        opened = np.nansum(panel.sales[: self.T].reshape(self.T, self.S, self.F), axis=-1) > 0
        dates = pd.DatetimeIndex(panel.dates[: self.end])
        eq = (dates[: self.T] >= "2016-04-16") & (dates[: self.T] <= "2016-05-16")
        valid = np.isfinite(panel.sales[: self.T].reshape(self.T, self.S, self.F)) & opened[:, :, None] & (~eq[:, None, None])
        sales_clean = np.where(valid, sales_raw, 0.0).astype(np.float32)
        y_log = np.where(valid, np.log1p(sales_clean), 0.0).astype(np.float32)

        self.sales_clean = sales_clean
        self.y_log = y_log
        self.bins = _sales_to_bin(sales_clean)
        self.valid = valid
        self.dates = dates
        self.dow = dates.dayofweek.to_numpy(dtype=np.int32)
        self.dom = dates.day.to_numpy(dtype=np.int32)
        self.dim = dates.days_in_month.to_numpy(dtype=np.int32)

        # Cumulative sums for multi-scale level, variance, & EXACT EMPIRICAL COUNT CDF!
        self.cy = _cumulative(y_log, 1)
        self.cy2 = _cumulative(y_log ** 2, 1)
        self.cv = _cumulative(valid.astype(np.float32), 1)
        self.c_eq0 = _cumulative(((sales_clean <= 1e-6) & valid).astype(np.float32), 1)
        self.c_le1 = _cumulative(((sales_clean < 1.5) & valid).astype(np.float32), 1)
        self.c_le3 = _cumulative(((sales_clean < 3.5) & valid).astype(np.float32), 1)
        self.c_le10 = _cumulative(((sales_clean < 10.5) & valid).astype(np.float32), 1)
        self.c_tail_y = _cumulative(np.where((sales_clean >= 10.5) & valid, y_log, 0.0), 1)
        self.c_tail_n = _cumulative(((sales_clean >= 10.5) & valid).astype(np.float32), 1)

        # Exact DOW cumulative sums
        self.dow_cy = np.zeros((7, self.T + 1, self.S, self.F), dtype=np.float64)
        self.dow_cv = np.zeros((7, self.T + 1, self.S, self.F), dtype=np.float64)
        self.dow_c0 = np.zeros((7, self.T + 1, self.S, self.F), dtype=np.float64)
        for d in range(7):
            m = (self.dow[: self.T] == d)[:, None, None] & valid
            self.dow_cy[d] = _cumulative(np.where(m, y_log, 0.0), 1)
            self.dow_cv[d] = _cumulative(m.astype(np.float32), 1)
            self.dow_c0[d] = _cumulative(((sales_clean <= 1e-6) & m).astype(np.float32), 1)

        # Run-length since last sale
        run0 = np.zeros((self.T + 1, self.S, self.F), dtype=np.float32)
        c0 = np.full((self.S, self.F), 60.0, dtype=np.float32)
        run0[0] = c0
        for t in range(self.T):
            v = valid[t]
            pos = (sales_clean[t] > 1e-6) & v
            c0 = np.where(pos, 0.0, np.where(v, np.minimum(c0 + 1.0, 200.0), c0))
            run0[t + 1] = c0
        self.run0_log = np.log1p(run0)

        # Promo channels + recent-90d & long-365d promo slopes
        p_raw = np.clip(panel.promos[: self.end].reshape(self.end, self.S, self.F), 0.0, None).astype(np.float32)
        p_log = np.log1p(p_raw).astype(np.float32)
        self.p_raw = p_raw
        self.p_log = p_log
        self.p_m1 = np.concatenate([p_log[:1], p_log[:-1]], axis=0)
        self.p_p1 = np.concatenate([p_log[1:], p_log[-1:]], axis=0)
        self.p_m7 = np.concatenate([np.repeat(p_log[:1], 7, axis=0), p_log[:-7]], axis=0)
        self.p_p7 = np.concatenate([p_log[7:], np.repeat(p_log[-1:], 7, axis=0)], axis=0)
        self.cp_all = _cumulative(p_log, 1)
        self.cp_tr = _cumulative(p_log[: self.T] * valid, 1)
        self.cp2_tr = _cumulative((p_log[: self.T] ** 2) * valid, 1)
        self.cpy_tr = _cumulative((p_log[: self.T] * y_log) * valid, 1)
        self.st_promo = p_log.mean(axis=2)  # (end, S)
        self.fm_promo = p_log.mean(axis=1)  # (end, F)

        # Store metadata & peer-type YoY fill
        meta = pd.read_csv(data_dir / "stores.csv").set_index("store_nbr").loc[panel.stores]
        self.st_type = pd.Categorical(meta["type"]).codes.astype(np.int64)
        self.st_state = pd.Categorical(meta["state"]).codes.astype(np.int64)
        self.n_types = int(self.st_type.max()) + 1
        self.n_states = int(self.st_state.max()) + 1

        self.tp_cy = np.zeros((self.n_types, self.T + 1, self.F), dtype=np.float64)
        self.tp_cv = np.zeros((self.n_types, self.T + 1, self.F), dtype=np.float64)
        for k in range(self.n_types):
            sub = self.st_type == k
            self.tp_cy[k] = _cumulative(y_log[:, sub].sum(axis=1), 1)
            self.tp_cv[k] = _cumulative(valid[:, sub].sum(axis=1).astype(np.float32), 1)

        self.cal, _ = _known_calendar(panel, data_dir)
        self.hol12 = build_granular_holidays_v22(panel, data_dir)
        self.tx = (full_tx[: self.end] / 8.0).astype(np.float32)
        self.ctx = _cumulative(self.tx, 1)
        self.oil_norm, self.oil_shock = _load_oil_series(panel, data_dir)
        self.is_last_wed = ((self.dow == 2) & ((self.dim - self.dom) < 7)).astype(np.float32)

    def _rmean(self, c_arr, n_arr, e_idx, w, s_idx):
        e = np.maximum(0, e_idx)
        l = np.maximum(0, e - w)
        cnt = n_arr[e, s_idx] - n_arr[l, s_idx]
        return (c_arr[e, s_idx] - c_arr[l, s_idx]) / np.maximum(1.0, cnt), cnt

    def batch_store_days(self, orig_d: np.ndarray, targ_d: np.ndarray, s_idx: np.ndarray):
        """Return (x_fam: (B, F, D_x), cal_vec: (B, D_c), base_tail: (B, F)) for store-day samples."""
        B = len(orig_d)
        tdow = self.dow[targ_d]
        h_norm = ((targ_d - orig_d + 1) / 16.0).astype(np.float32)

        m3, _ = self._rmean(self.cy, self.cv, orig_d, 3, s_idx)
        m7, _ = self._rmean(self.cy, self.cv, orig_d, 7, s_idx)
        m14, _ = self._rmean(self.cy, self.cv, orig_d, 14, s_idx)
        m28, _ = self._rmean(self.cy, self.cv, orig_d, 28, s_idx)
        m56, _ = self._rmean(self.cy, self.cv, orig_d, 56, s_idx)
        m91, _ = self._rmean(self.cy, self.cv, orig_d, 91, s_idx)
        m365, _ = self._rmean(self.cy, self.cv, orig_d, 365, s_idx)

        m28_sq, _ = self._rmean(self.cy2, self.cv, orig_d, 28, s_idx)
        sd28 = np.sqrt(np.maximum(0.0, m28_sq - m28 ** 2))

        # Exact empirical count CDF at origin!
        p0_14, _ = self._rmean(self.c_eq0, self.cv, orig_d, 14, s_idx)
        p0_28, _ = self._rmean(self.c_eq0, self.cv, orig_d, 28, s_idx)
        p0_91, _ = self._rmean(self.c_eq0, self.cv, orig_d, 91, s_idx)
        ple1_28, _ = self._rmean(self.c_le1, self.cv, orig_d, 28, s_idx)
        ple3_28, _ = self._rmean(self.c_le3, self.cv, orig_d, 28, s_idx)
        ple10_28, _ = self._rmean(self.c_le10, self.cv, orig_d, 28, s_idx)
        ple1_91, _ = self._rmean(self.c_le1, self.cv, orig_d, 91, s_idx)
        ple3_91, _ = self._rmean(self.c_le3, self.cv, orig_d, 91, s_idx)
        ple10_91, _ = self._rmean(self.c_le10, self.cv, orig_d, 91, s_idx)

        # Conditional historical tail mean (>= 10.5) for anchor
        lo91 = np.maximum(0, orig_d - 91)
        tn91 = self.c_tail_n[orig_d, s_idx] - self.c_tail_n[lo91, s_idx]
        ty91 = np.where(tn91 >= 1.0, (self.c_tail_y[orig_d, s_idx] - self.c_tail_y[lo91, s_idx]) / np.maximum(1.0, tn91), np.maximum(m28, TAIL_FLOOR))

        # Exact DOW baselines (28d, 56d, 91d) & DOW zero-rate
        lo28 = np.maximum(0, orig_d - 28)
        lo56 = np.maximum(0, orig_d - 56)
        dc28 = self.dow_cv[tdow, orig_d, s_idx] - self.dow_cv[tdow, lo28, s_idx]
        d28 = np.where(dc28 >= 1.0, (self.dow_cy[tdow, orig_d, s_idx] - self.dow_cy[tdow, lo28, s_idx]) / np.maximum(1.0, dc28), m28)
        d0_56 = (self.dow_c0[tdow, orig_d, s_idx] - self.dow_c0[tdow, lo56, s_idx]) / np.maximum(1.0, self.dow_cv[tdow, orig_d, s_idx] - self.dow_cv[tdow, lo56, s_idx])
        dc56 = self.dow_cv[tdow, orig_d, s_idx] - self.dow_cv[tdow, lo56, s_idx]
        d56 = np.where(dc56 >= 1.0, (self.dow_cy[tdow, orig_d, s_idx] - self.dow_cy[tdow, lo56, s_idx]) / np.maximum(1.0, dc56), m56)
        dc91 = self.dow_cv[tdow, orig_d, s_idx] - self.dow_cv[tdow, lo91, s_idx]
        d91 = np.where(dc91 >= 1.0, (self.dow_cy[tdow, orig_d, s_idx] - self.dow_cy[tdow, lo91, s_idx]) / np.maximum(1.0, dc91), m91)

        # Same-DOW point lag
        w_shift = ((targ_d - orig_d) // 7 + 1) * 7
        lag1w = np.maximum(0, targ_d - w_shift)
        y_l1w = np.where(self.valid[lag1w, s_idx], self.y_log[lag1w, s_idx], d28)

        # Peer-filled YoY seasonal delta
        tpc = self.st_type[s_idx]
        e364 = np.maximum(0, targ_d - 364 + 8)
        l364 = np.maximum(0, e364 - 15)
        eo364 = np.maximum(0, orig_d - 364)
        lo364 = np.maximum(0, eo364 - 28)
        tp_ly_t = (self.tp_cy[tpc, e364] - self.tp_cy[tpc, l364]) / np.maximum(1.0, self.tp_cv[tpc, e364] - self.tp_cv[tpc, l364])
        tp_ly_o = (self.tp_cy[tpc, eo364] - self.tp_cy[tpc, lo364]) / np.maximum(1.0, self.tp_cv[tpc, eo364] - self.tp_cv[tpc, lo364])
        peer_yoy = np.where((orig_d >= 400)[:, None], tp_ly_t - tp_ly_o, 0.0)
        own_ly_t, c_olt = self._rmean(self.cy, self.cv, e364, 15, s_idx)
        own_ly_o, c_olo = self._rmean(self.cy, self.cv, eo364, 28, s_idx)
        own_yoy = np.where((orig_d >= 400)[:, None] & (c_olt >= 3) & (c_olo >= 5), own_ly_t - own_ly_o, peer_yoy)

        # Promo channels + recent-90d & 365d slopes
        p_now = self.p_log[targ_d, s_idx]
        p_o28 = (self.cp_all[orig_d, s_idx] - self.cp_all[lo28, s_idx]) / np.maximum(1.0, (orig_d - lo28)[:, None])
        dp_28 = p_now - p_o28

        cnt90 = np.maximum(1.0, self.cv[orig_d, s_idx] - self.cv[lo91, s_idx])
        my90 = (self.cy[orig_d, s_idx] - self.cy[lo91, s_idx]) / cnt90
        mp90 = (self.cp_tr[orig_d, s_idx] - self.cp_tr[lo91, s_idx]) / cnt90
        mp2_90 = (self.cp2_tr[orig_d, s_idx] - self.cp2_tr[lo91, s_idx]) / cnt90
        mpy90 = (self.cpy_tr[orig_d, s_idx] - self.cpy_tr[lo91, s_idx]) / cnt90
        slope90 = np.clip((mpy90 - mp90 * my90) / (np.maximum(0.0, mp2_90 - mp90 ** 2) + 0.08), -0.4, 2.0)

        lo365 = np.maximum(0, orig_d - 365)
        cnt365 = np.maximum(1.0, self.cv[orig_d, s_idx] - self.cv[lo365, s_idx])
        my365 = (self.cy[orig_d, s_idx] - self.cy[lo365, s_idx]) / cnt365
        mp365 = (self.cp_tr[orig_d, s_idx] - self.cp_tr[lo365, s_idx]) / cnt365
        mp2_365 = (self.cp2_tr[orig_d, s_idx] - self.cp2_tr[lo365, s_idx]) / cnt365
        mpy365 = (self.cpy_tr[orig_d, s_idx] - self.cpy_tr[lo365, s_idx]) / cnt365
        slope365 = np.clip((mpy365 - mp365 * my365) / (np.maximum(0.0, mp2_365 - mp365 ** 2) + 0.08), -0.4, 2.0)

        x_fam = np.stack(
            [
                m3, m7, m14, m28, m56, m91, m365,
                m3 - m14, m7 - m28, m14 - m56, m28 - m91,
                d28, d56, d91, d28 - m28, d56 - m56, y_l1w, sd28,
                p0_14, p0_28, p0_91, d0_56,
                ple1_28, ple3_28, ple10_28, ple1_91, ple3_91, ple10_91,
                ty91, self.run0_log[orig_d, s_idx],
                own_yoy, peer_yoy,
                p_now, np.clip(self.p_raw[targ_d, s_idx] / 50.0, 0.0, 8.0),
                p_o28, dp_28, slope90, slope365, slope90 * dp_28,
                self.p_m1[targ_d, s_idx] - p_now,
                self.p_p1[targ_d, s_idx] - p_now,
                self.p_m7[targ_d, s_idx] - p_now,
                self.p_p7[targ_d, s_idx] - p_now,
                self.fm_promo[targ_d],
            ],
            axis=-1,
        ).astype(np.float32)  # (B, F, 44)

        tx_now = self.tx[targ_d, s_idx]
        tx_o28 = (self.ctx[orig_d, s_idx] - self.ctx[lo28, s_idx]) / np.maximum(1.0, orig_d - lo28)
        dow_oh = np.eye(7, dtype=np.float32)[tdow]
        cal_vec = np.hstack([
            np.column_stack([
                h_norm,
                self.dom[targ_d] / 31.0,
                self.is_last_wed[targ_d],
                self.st_promo[targ_d, s_idx],
                tx_now,
                tx_now - tx_o28,
                self.oil_norm[targ_d],
                self.oil_shock[targ_d],
            ]).astype(np.float32),
            dow_oh,
            self.cal[targ_d],
            self.hol12[targ_d, s_idx],
        ]).astype(np.float32)

        # Clean tail baseline anchor (>= TAIL_FLOOR)
        base_tail = np.maximum(0.55 * d28 + 0.45 * ty91, TAIL_FLOOR).astype(np.float32)
        return x_fam, cal_vec, base_tail


class _BayesDiscreteCountNetV23(nn.Module):
    """Cross-Family Attention + 13-Atom Discrete Count PMF + Conditional Tail Head."""

    def __init__(self, d_fam: int, d_cal: int, n_stores: int, n_families: int, n_types: int, d_model: int = 128):
        super().__init__()
        self.s_emb = nn.Embedding(n_stores, 16)
        self.tp_emb = nn.Embedding(n_types, 6)
        self.f_emb = nn.Embedding(n_families, 16)
        self.in_proj = nn.Sequential(
            nn.Linear(d_fam + d_cal + 38, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        # Cross-family attention across the 33 families in the same store-day!
        self.attn_ln = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.08, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(d_model * 2, d_model),
        )
        self.head_logits = nn.Linear(d_model, 13)  # 12 exact discrete atoms + 1 tail class
        self.head_tail = nn.Linear(d_model, 1)     # residual over base_tail for sales >= 10.5
        self.register_buffer("bin_vals", torch.from_numpy(BIN_VALUES))

    def forward(self, x_fam, cal_vec, base_tail, s_id, tp_id):
        B, F_n, _ = x_fam.shape
        se = self.s_emb(s_id)
        te = self.tp_emb(tp_id)
        ctx = torch.cat([cal_vec, se, te], dim=-1).unsqueeze(1).expand(B, F_n, -1)
        fe = self.f_emb(torch.arange(F_n, device=x_fam.device)).unsqueeze(0).expand(B, F_n, -1)
        h = self.in_proj(torch.cat([x_fam, ctx, fe], dim=-1))
        hn = self.attn_ln(h)
        ao, _ = self.attn(hn, hn, hn, need_weights=False)
        h = h + ao
        h = h + self.ffn(h)

        logits = self.head_logits(h)  # (B, F, 13)
        probs = F.softmax(logits, dim=-1)
        # Conditional tail log-sales strictly >= TAIL_FLOOR
        z_tail = TAIL_FLOOR + F.softplus((base_tail - TAIL_FLOOR) + self.head_tail(h).squeeze(-1))
        # Exact Bayes-optimal RMSLE expectation!
        z_disc = (probs[..., :12] * self.bin_vals).sum(dim=-1)
        z_bayes = z_disc + probs[..., 12] * z_tail
        return z_bayes, logits, probs, z_tail


def predict_v23_bayes_discrete_count(
    panel: NeuralPanelData,
    data_dir: Path,
    full_tx: np.ndarray,
    seed: int = 23401,
    steps: int = 3400,
    n_store_days: int = 26000,
    threads: int = 4,
) -> np.ndarray:
    """Train one seed of Bayes-Optimal Discrete Count Net and return (H, S*F) sales."""
    pin_worker_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    data = _DiscreteCountPanelV23(panel, data_dir, full_tx)
    T, H, S, F_n = data.T, data.H, data.S, data.F

    # Sample store-days spanning 4Y with recency + July/Aug seasonal focus
    min_d = max(92, T - 1350)
    days_pool = np.arange(min_d, T)
    months = data.dates[days_pool].month.to_numpy()
    age = (T - days_pool).astype(np.float64)
    day_w = np.exp(-age / 520.0) * np.where((months >= 6) & (months <= 9), 1.35, 1.0)
    day_w = np.where(age <= 180, day_w * 1.45, day_w)
    day_p = day_w / day_w.sum()

    targ_s = rng.choice(days_pool, size=n_store_days, replace=True, p=day_p)
    store_s = rng.integers(0, S, size=n_store_days)
    orig_s = targ_s - rng.integers(0, H, size=n_store_days)
    ok = (orig_s >= 92) & data.valid[targ_s, store_s].any(axis=1)
    targ_s, store_s, orig_s = targ_s[ok], store_s[ok], orig_s[ok]

    x_tr, cal_tr, bt_tr = data.batch_store_days(orig_s, targ_s, store_s)
    y_tr = data.y_log[targ_s, store_s]
    b_tr = data.bins[targ_s, store_s]
    v_tr = data.valid[targ_s, store_s].astype(np.float32)
    tp_tr = data.st_type[store_s]

    # Standardize features cleanly
    xf_mu = x_tr.mean(axis=(0, 1), keepdims=True)
    xf_sd = np.maximum(x_tr.std(axis=(0, 1), keepdims=True), 1e-4)
    x_tr = np.clip((x_tr - xf_mu) / xf_sd, -8.0, 8.0).astype(np.float32)

    c_mu = cal_tr.mean(axis=0, keepdims=True)
    c_sd = np.maximum(cal_tr.std(axis=0, keepdims=True), 1e-4)
    cal_tr = np.clip((cal_tr - c_mu) / c_sd, -8.0, 8.0).astype(np.float32)

    model = _BayesDiscreteCountNetV23(x_tr.shape[-1], cal_tr.shape[-1], S, F_n, data.n_types, d_model=128)
    ema = _BayesDiscreteCountNetV23(x_tr.shape[-1], cal_tr.shape[-1], S, F_n, data.n_types, d_model=128)
    ema.load_state_dict(model.state_dict())

    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=2.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.2e-4)

    tx = torch.from_numpy(x_tr)
    tc = torch.from_numpy(cal_tr)
    tbt = torch.from_numpy(bt_tr)
    ty = torch.from_numpy(y_tr)
    tb = torch.from_numpy(b_tr)
    tv = torch.from_numpy(v_tr)
    ts = torch.from_numpy(store_s.astype(np.int64))
    ttp = torch.from_numpy(tp_tr)

    N = len(targ_s)
    bs = 96
    # Ordinal thresholds over bins: >=1 (sales>0), >=2 (>=0.75), >=4 (>=2.5), >=7 (>=5.5), >=12 (>=10.5)
    ord_cuts = [1, 2, 4, 7, 12]

    for step in range(steps):
        idx = rng.integers(0, N, size=bs)
        z_b, logits, probs, z_tail = model(tx[idx], tc[idx], tbt[idx], ts[idx], ttp[idx])
        yb, bb, vb = ty[idx], tb[idx], tv[idx]
        denom = torch.clamp(vb.sum(), min=1.0)

        # 1. Exact Direct RMSLE MSE on Bayes-optimal expectation
        l_mse = (((z_b - yb) ** 2) * vb).sum() / denom

        # 2. Exact 13-atom Discrete Count Cross-Entropy
        ce_raw = F.cross_entropy(logits.reshape(-1, 13), bb.reshape(-1), reduction="none").reshape(bs, F_n)
        l_ce = (ce_raw * vb).sum() / denom

        # 3. Monotonic Ordinal CDF BCE (sharpens transitions at 0, 1, 3, 6, 10)
        l_ord = 0.0
        for cut in ord_cuts:
            p_ge = torch.clamp(probs[..., cut:].sum(dim=-1), 1e-5, 1.0 - 1e-5)
            t_ge = (bb >= cut).float()
            l_ord = l_ord + (F.binary_cross_entropy(p_ge, t_ge, reduction="none") * vb).sum() / denom
        l_ord = l_ord / len(ord_cuts)

        # 4. Conditional Tail MSE for sales >= 10.5
        tm = ((bb == 12).float()) * vb
        l_tail = (((z_tail - yb) ** 2) * tm).sum() / torch.clamp(tm.sum(), min=1.0)

        loss = l_mse + 0.16 * l_ce + 0.14 * l_ord + 0.28 * l_tail
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step >= steps // 3:
            with torch.no_grad():
                for ep, p in zip(ema.parameters(), model.parameters()):
                    ep.mul_(0.992).add_(p, alpha=0.008)

    # Predict all H x S store-days
    t_te = np.repeat(np.arange(T, data.end), S)
    s_te = np.tile(np.arange(S), H)
    o_te = np.full_like(t_te, T)
    x_te, cal_te, bt_te = data.batch_store_days(o_te, t_te, s_te)
    x_te = np.clip((x_te - xf_mu) / xf_sd, -8.0, 8.0).astype(np.float32)
    cal_te = np.clip((cal_te - c_mu) / c_sd, -8.0, 8.0).astype(np.float32)

    ema.eval()
    with torch.no_grad():
        z_out, _, _, _ = ema(
            torch.from_numpy(x_te),
            torch.from_numpy(cal_te),
            torch.from_numpy(bt_te),
            torch.from_numpy(s_te.astype(np.int64)),
            torch.from_numpy(data.st_type[s_te]),
        )
    z_np = np.clip(z_out.numpy().reshape(H, S, F_n), 0.0, 14.0)
    return np.expm1(z_np).reshape(H, S * F_n)
