"""Các mô hình dự báo chuỗi thời gian học máy xây dựng trên kiến trúc sktime (v4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sktime.forecasting.base import BaseForecaster, ForecastingHorizon
from sktime.forecasting.compose import (
    ForecastingPipeline,
    TransformedTargetForecaster,
    YfromX,
)
from sktime.transformations.series.date import DateTimeFeatures
from xgboost import XGBRegressor

from src.features import (
    VALID_ROW_COL,
    PanelLagWindowTransformer,
    PanelLog1pScaledTransformer,
    PanelLog1pTransformer,
    compute_promo_lift_stats,
)
from src.metrics import rmsle


def _compute_recency_weights(dates: pd.Index | np.ndarray, decay: float) -> np.ndarray:
    """Tính trọng số mẫu giảm dần theo hàm mũ cho các quan sát xa trong quá khứ."""
    d_ts = pd.to_datetime(dates)
    max_d = d_ts.max()
    days_ago = np.asarray((max_d - d_ts).days, dtype=np.float32)
    return np.exp(-decay * days_ago / 365.25).astype(np.float32)


class DropWarmupRegressor(BaseEstimator, RegressorMixin):
    """Bộ bọc hồi quy chuẩn scikit-learn dùng trong `YfromX` hoặc `PanelMultiHorizonDirectForecaster`."""

    def __init__(self, estimator, warmup_col: str = "y_lag_16", recency_decay: float = 0.65):
        self.estimator = estimator
        self.warmup_col = warmup_col
        self.recency_decay = recency_decay

    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            valid_mask = np.ones(len(X), dtype=bool)
            if self.warmup_col in X.columns:
                valid_mask &= X[self.warmup_col].notna().to_numpy()
            if VALID_ROW_COL in X.columns:
                valid_mask &= X[VALID_ROW_COL].to_numpy() == 1
            self.feature_cols_ = [c for c in X.columns if c != VALID_ROW_COL]
            X_fit = X.loc[valid_mask, self.feature_cols_]
            y_fit = np.asarray(y)[valid_mask]

            sample_weight = None
            if self.recency_decay > 0 and isinstance(X_fit.index, pd.MultiIndex):
                sample_weight = _compute_recency_weights(X_fit.index.get_level_values(-1), self.recency_decay)
        else:
            self.feature_cols_ = None
            X_fit = X
            y_fit = np.asarray(y)
            sample_weight = None

        self.estimator_ = clone(self.estimator)
        if sample_weight is not None:
            self.estimator_.fit(X_fit, y_fit, sample_weight=sample_weight)
        else:
            self.estimator_.fit(X_fit, y_fit)
        return self

    def predict(self, X):
        X_in = X[self.feature_cols_] if (isinstance(X, pd.DataFrame) and self.feature_cols_ is not None) else X
        preds = np.asarray(self.estimator_.predict(X_in), dtype=np.float64)
        preds = np.clip(preds, 0.0, None)
        if isinstance(X, pd.DataFrame):
            if "series_all_max" in X.columns:
                preds = np.where(X["series_all_max"].to_numpy() <= 1e-8, 0.0, preds)
            if "series_hist_max" in X.columns:
                no_promo = (X["has_promo"].to_numpy() <= 0) if "has_promo" in X.columns else True
                preds = np.where((X["series_hist_max"].to_numpy() <= 1e-8) & no_promo, 0.0, preds)
            if "is_dec25" in X.columns:
                preds = np.where(X["is_dec25"].to_numpy() == 1, 0.0, preds)
        return preds


class PanelSeasonalNaiveForecaster(BaseForecaster):
    """Forecaster chuẩn sktime thực hiện dự báo Seasonal Naive theo chu kỳ mùa vụ `sp`."""

    _tags = {
        "scitype:y": "univariate",
        "y_inner_mtype": ["pd.DataFrame", "pd-multiindex", "pd_multiindex_hier"],
        "X_inner_mtype": ["pd.DataFrame", "pd-multiindex", "pd_multiindex_hier"],
        "ignores-exogenous-X": True,
        "requires-fh-in-fit": False,
        "capability:missing_values": False,
    }

    def __init__(self, sp: int = 7, window_weeks: int = 1):
        self.sp = sp
        self.window_weeks = window_weeks
        super().__init__()

    def _fit(self, y, X=None, fh=None):
        self._target_col_ = y.columns[0]
        self._inst_idx_ = y.index.droplevel(-1).unique()
        self._index_names_ = list(y.index.names)
        lookback = self.sp * self.window_weeks
        dates = y.index.get_level_values(-1).unique().sort_values()
        recent_dates = dates[-lookback:]
        y_recent = y[y.index.get_level_values(-1).isin(recent_dates)].copy()
        y_recent = y_recent.assign(_dow=y_recent.index.get_level_values(-1).dayofweek)
        self._dow_means_ = (
            y_recent.groupby([y_recent.index.get_level_values(0), y_recent.index.get_level_values(1), "_dow"])[
                self._target_col_
            ]
            .mean()
        )
        return self

    def _predict(self, fh: ForecastingHorizon, X=None):
        fh_abs = fh.to_absolute_index(self.cutoff)
        inst_idx = self._inst_idx_
        pred_idx = pd.MultiIndex.from_tuples(
            [inst + (d,) if isinstance(inst, tuple) else (inst, d) for inst in inst_idx for d in fh_abs],
            names=self._index_names_,
        )
        lookup_idx = pd.MultiIndex.from_arrays(
            [
                pred_idx.get_level_values(0),
                pred_idx.get_level_values(1),
                pred_idx.get_level_values(2).dayofweek,
            ]
        )
        vals = self._dow_means_.reindex(lookup_idx).fillna(0.0).to_numpy(dtype=np.float64)
        return pd.DataFrame({self._target_col_: vals}, index=pred_idx)


class PanelMultiHorizonDirectForecaster(BaseForecaster):
    """Forecaster Direct đa chặng theo chân trời dự báo chuẩn `sktime` (`BaseForecaster`)."""

    _tags = {
        "scitype:y": "univariate",
        "y_inner_mtype": ["pd_multiindex_hier"],
        "X_inner_mtype": ["pd_multiindex_hier"],
        "ignores-exogenous-X": False,
        "capability:exogenous": True,
        "requires-fh-in-fit": False,
        "capability:missing_values": True,
    }

    def __init__(
        self,
        estimator=None,
        bands: tuple[tuple[int, int, int], ...] = ((1, 3, 3), (4, 7, 7), (8, 12, 12), (13, 16, 16)),
        recency_decay: float = 0.65,
    ):
        self.estimator = estimator
        self.bands = bands
        self.recency_decay = recency_decay
        super().__init__()

    def _fit(self, y, X, fh=None):
        self._target_col_ = y.columns[0]
        self._index_names_ = list(y.index.names)
        self._inst_idx_ = y.index.droplevel(-1).unique()

        base_est = self.estimator if self.estimator is not None else LGBMRegressor(n_estimators=800, verbose=-1)
        self._band_models_ = []

        if VALID_ROW_COL in X.columns:
            any_valid = X[VALID_ROW_COL].groupby(level=-1, sort=False).max()
            fit_dates = any_valid[any_valid > 0].index
            fit_date_mask = X.index.get_level_values(-1).isin(fit_dates)
            X_for_fit = X.loc[fit_date_mask]
            y_for_fit = y.loc[fit_date_mask, self._target_col_].to_numpy()
        else:
            X_for_fit = X
            y_for_fit = y[self._target_col_].to_numpy()

        for h_start, h_end, min_lag in self.bands:
            lag_tf = PanelLagWindowTransformer(min_lag=min_lag)
            lag_tf.fit(X, y=y)
            Xt = lag_tf.transform(X_for_fit)
            reg = DropWarmupRegressor(
                clone(base_est),
                warmup_col=f"y_lag_{min_lag}",
                recency_decay=self.recency_decay,
            )
            reg.fit(Xt, y_for_fit)
            self._band_models_.append((h_start, h_end, min_lag, lag_tf, reg))

        return self

    def _predict(self, fh: ForecastingHorizon, X=None):
        fh_rel = np.asarray(fh.to_relative(self.cutoff), dtype=int)
        fh_abs = fh.to_absolute_index(self.cutoff)
        step_to_date = dict(zip(fh_rel, fh_abs))

        band_preds = []
        covered_steps = set()

        for h_start, h_end, _, lag_tf, reg in self._band_models_:
            steps_in_band = [s for s in fh_rel if h_start <= s <= h_end]
            if not steps_in_band:
                continue
            covered_steps.update(steps_in_band)
            dates_in_band = [step_to_date[s] for s in steps_in_band]
            band_mask = X.index.get_level_values(-1).isin(dates_in_band)
            X_band = X.loc[band_mask]
            Xt_band = lag_tf.transform(X_band)
            preds_band = reg.predict(Xt_band)
            band_preds.append(pd.DataFrame({self._target_col_: preds_band}, index=X_band.index))

        extra_steps = [s for s in fh_rel if s not in covered_steps]
        if extra_steps:
            _, _, _, lag_tf_last, reg_last = self._band_models_[-1]
            dates_extra = [step_to_date[s] for s in extra_steps]
            extra_mask = X.index.get_level_values(-1).isin(dates_extra)
            X_extra = X.loc[extra_mask]
            Xt_extra = lag_tf_last.transform(X_extra)
            preds_extra = reg_last.predict(Xt_extra)
            band_preds.append(pd.DataFrame({self._target_col_: preds_extra}, index=X_extra.index))

        combined = pd.concat(band_preds, axis=0)
        expected_idx = pd.MultiIndex.from_tuples(
            [inst + (d,) for inst in self._inst_idx_ for d in fh_abs],
            names=self._index_names_,
        )
        return combined.reindex(expected_idx)


class PanelRecursiveGlobalForecaster(BaseForecaster):
    """Forecaster đệ quy toàn cục (Global Recursive Reduction) chuẩn sktime (v4: YoY Delta + Promo Lift + 8w DOW)."""

    _tags = {
        "scitype:y": "univariate",
        "y_inner_mtype": ["pd_multiindex_hier"],
        "X_inner_mtype": ["pd_multiindex_hier"],
        "ignores-exogenous-X": False,
        "capability:exogenous": True,
        "requires-fh-in-fit": False,
        "capability:missing_values": True,
    }

    def __init__(
        self,
        estimator=None,
        lags: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 14, 21, 28, 56),
        use_yearly_lag: bool = True,
        recency_decay: float = 0.65,
    ):
        self.estimator = estimator
        self.lags = lags
        self.use_yearly_lag = use_yearly_lag
        self.recency_decay = recency_decay
        super().__init__()

    def _extract_step_features_from_buffer(self, buf: np.ndarray) -> dict[str, np.ndarray]:
        """Trích xuất đặc trưng trễ từ ma trận lịch sử `buf` kích thước `(n_series, buffer_len)`."""
        feats: dict[str, np.ndarray] = {}
        for lag in self.lags:
            feats[f"rec_lag_{lag}"] = buf[:, -lag].astype(np.float32)

        r3_mean = buf[:, -3:].mean(axis=1).astype(np.float32)
        r7_mean = buf[:, -7:].mean(axis=1).astype(np.float32)
        r7_std = buf[:, -7:].std(axis=1).astype(np.float32)
        r7_med = np.median(buf[:, -7:], axis=1).astype(np.float32)
        r14_mean = buf[:, -14:].mean(axis=1).astype(np.float32)
        r28_mean = buf[:, -28:].mean(axis=1).astype(np.float32)
        r56_mean = buf[:, -56:].mean(axis=1).astype(np.float32)

        feats["rec_roll_mean_3"] = r3_mean
        feats["rec_roll_mean_7"] = r7_mean
        feats["rec_roll_std_7"] = r7_std
        feats["rec_roll_median_7"] = r7_med
        feats["rec_roll_mean_14"] = r14_mean
        feats["rec_roll_mean_28"] = r28_mean
        feats["rec_roll_mean_56"] = r56_mean
        feats["rec_same_dow_4w"] = buf[:, [-7, -14, -21, -28]].mean(axis=1).astype(np.float32)
        feats["rec_same_dow_8w"] = buf[:, [-7, -14, -21, -28, -35, -42, -49, -56]].mean(axis=1).astype(np.float32)
        feats["rec_trend_7_28"] = (r7_mean - r28_mean).astype(np.float32)

        if self._has_yoy_ and buf.shape[1] >= 381:
            feats["rec_lag_364"] = buf[:, -364].astype(np.float32)
            yoy_cur7 = buf[:, -367:-360].mean(axis=1).astype(np.float32)
            yoy_prev14 = buf[:, -381:-367].mean(axis=1).astype(np.float32)
            yoy_delta = (yoy_cur7 - yoy_prev14).astype(np.float32)
            feats["rec_yoy_roll_7"] = yoy_cur7
            feats["rec_yoy_seasonal_delta"] = yoy_delta
            feats["rec_yoy_projected"] = (r14_mean + yoy_delta).astype(np.float32)
        if self._has_lag728_ and buf.shape[1] >= 728:
            feats["rec_lag_728"] = buf[:, -728].astype(np.float32)

        lag1 = buf[:, -1]
        s_sum = np.bincount(self._store_inv_, weights=lag1, minlength=self._n_stores_)
        f_sum = np.bincount(self._family_inv_, weights=lag1, minlength=self._n_families_)
        feats["rec_store_lag1_mean"] = (s_sum[self._store_inv_] / self._store_counts_[self._store_inv_]).astype(
            np.float32
        )
        feats["rec_family_lag1_mean"] = (f_sum[self._family_inv_] / self._family_counts_[self._family_inv_]).astype(
            np.float32
        )
        return feats

    def _fit(self, y, X, fh=None):
        self._target_col_ = y.columns[0]
        self._index_names_ = list(y.index.names)
        base_lag = max(max(self.lags), 56)

        y_sorted = y.sort_index()
        X_sorted = X.reindex(y_sorted.index)

        pairs = y_sorted.index.droplevel(-1).unique()
        dates = y_sorted.index.get_level_values(-1).unique().sort_values()
        n_series = len(pairs)
        n_dates = len(dates)
        self._pairs_ = pairs
        self._has_yoy_ = bool(self.use_yearly_lag and n_dates > 385)
        self._has_lag728_ = bool(self.use_yearly_lag and n_dates > 1100)
        buf_len = 735 if self._has_lag728_ else (385 if self._has_yoy_ else base_lag)

        stores_arr = pairs.get_level_values(0).to_numpy()
        fams_arr = pairs.get_level_values(1).to_numpy()
        _, store_inv, store_counts = np.unique(stores_arr, return_inverse=True, return_counts=True)
        _, family_inv, family_counts = np.unique(fams_arr, return_inverse=True, return_counts=True)
        self._store_inv_ = store_inv
        self._store_counts_ = store_counts.astype(np.float32)
        self._n_stores_ = len(store_counts)
        self._family_inv_ = family_inv
        self._family_counts_ = family_counts.astype(np.float32)
        self._n_families_ = len(family_counts)

        # Trích xuất chỉ số thành phố & cụm cửa hàng của từng chuỗi (rất quan trọng khi tách By-Family!)
        if "city_code" in X_sorted.columns:
            city_per_series = X_sorted["city_code"].to_numpy().reshape(n_series, n_dates)[:, 0]
            _, c_inv, c_cnt = np.unique(city_per_series, return_inverse=True, return_counts=True)
            self._city_inv_ = c_inv
            self._city_counts_ = c_cnt.astype(np.float32)
            self._n_cities_ = len(c_cnt)
        else:
            self._city_inv_ = None
        if "cluster_code" in X_sorted.columns:
            clus_per_series = X_sorted["cluster_code"].to_numpy().reshape(n_series, n_dates)[:, 0]
            _, k_inv, k_cnt = np.unique(clus_per_series, return_inverse=True, return_counts=True)
            self._clus_inv_ = k_inv
            self._clus_counts_ = k_cnt.astype(np.float32)
            self._n_clus_ = len(k_cnt)
        else:
            self._clus_inv_ = None

        Y_mat = y_sorted[self._target_col_].to_numpy(dtype=np.float32).reshape(n_series, n_dates)
        if VALID_ROW_COL in X_sorted.columns:
            v_flat = X_sorted[VALID_ROW_COL].to_numpy(dtype=np.int8) == 1
            V_mat = v_flat.reshape(n_series, n_dates)
        else:
            v_flat = np.ones(len(X_sorted), dtype=bool)
            V_mat = np.ones((n_series, n_dates), dtype=bool)

        Y_masked = np.where(V_mat, Y_mat, np.nan)
        valid_counts = V_mat.sum(axis=1)
        has_valid = valid_counts > 0

        s_mean = np.zeros(n_series, dtype=np.float32)
        s_std = np.zeros(n_series, dtype=np.float32)
        s_max = np.zeros(n_series, dtype=np.float32)
        s_zrate = np.ones(n_series, dtype=np.float32)

        if np.any(has_valid):
            s_mean[has_valid] = np.nanmean(Y_masked[has_valid], axis=1).astype(np.float32)
            s_std[has_valid] = np.nanstd(Y_masked[has_valid], axis=1).astype(np.float32)
            s_max = Y_mat[:, -min(n_dates, 400) :].max(axis=1).astype(np.float32)
            zero_hits = ((Y_mat <= 1e-6) & V_mat).sum(axis=1)
            s_zrate[has_valid] = (zero_hits[has_valid] / valid_counts[has_valid]).astype(np.float32)

        self._series_mean_ = s_mean
        self._series_std_ = s_std
        self._series_max_ = s_max
        self._series_all_max_ = Y_mat.max(axis=1).astype(np.float32)
        self._series_zero_rate_ = s_zrate
        self._last_buffer_ = Y_mat[:, -buf_len:].copy()

        if "has_promo" in X_sorted.columns:
            self._series_promo_lift_ = compute_promo_lift_stats(
                Y_mat.reshape(-1),
                X_sorted["has_promo"].to_numpy(dtype=np.int8),
                v_flat,
                n_series=n_series,
                n_dates=n_dates,
            )
        else:
            self._series_promo_lift_ = np.zeros(n_series, dtype=np.float32)

        recent_start = max(0, n_dates - 180)
        Y_rec = Y_masked[:, recent_start:]
        dows_rec = dates[recent_start:].dayofweek.to_numpy()
        dow_prof_mat = np.repeat(s_mean[:, None], 7, axis=1)
        for d_i in range(7):
            d_cols = Y_rec[:, dows_rec == d_i]
            if d_cols.shape[1] > 0:
                has_d = ~np.all(np.isnan(d_cols), axis=1)
                if np.any(has_d):
                    dow_prof_mat[has_d, d_i] = np.nanmean(d_cols[has_d], axis=1).astype(np.float32)
        self._dow_prof_mat_ = dow_prof_mat

        recent35_start = max(0, n_dates - 35)
        Y_rec35 = Y_masked[:, recent35_start:]
        dows_rec35 = dates[recent35_start:].dayofweek.to_numpy()
        dow_prof35_mat = dow_prof_mat.copy()
        for d_i in range(7):
            d_cols35 = Y_rec35[:, dows_rec35 == d_i]
            if d_cols35.shape[1] > 0:
                has_d35 = ~np.all(np.isnan(d_cols35), axis=1)
                if np.any(has_d35):
                    dow_prof35_mat[has_d35, d_i] = np.nanmean(d_cols35[has_d35], axis=1).astype(np.float32)
        self._dow_prof35_mat_ = dow_prof35_mat

        # Chỉ xây ma trận đặc trưng cho các ngày có ít nhất 1 mẫu hợp lệ (bỏ qua năm mồi 2014 nhanh gấp đôi!)
        any_valid_date = V_mat.any(axis=0)
        start_t = max(base_lag, int(np.argmax(any_valid_date)) if np.any(any_valid_date) else base_lag)
        valid_t = np.arange(start_t, n_dates)
        n_valid = len(valid_t)
        valid_dows = dates[valid_t].dayofweek.to_numpy()

        lag_cols: dict[str, np.ndarray] = {}
        for lag in self.lags:
            lag_cols[f"rec_lag_{lag}"] = Y_mat[:, valid_t - lag].reshape(-1)

        sw3 = np.lib.stride_tricks.sliding_window_view(Y_mat, 3, axis=1)
        sw7 = np.lib.stride_tricks.sliding_window_view(Y_mat, 7, axis=1)
        sw14 = np.lib.stride_tricks.sliding_window_view(Y_mat, 14, axis=1)
        sw28 = np.lib.stride_tricks.sliding_window_view(Y_mat, 28, axis=1)
        sw56 = np.lib.stride_tricks.sliding_window_view(Y_mat, 56, axis=1)

        r3_mean = sw3[:, valid_t - 3].mean(axis=-1)
        r7_win = sw7[:, valid_t - 7]
        r7_mean = r7_win.mean(axis=-1)
        r7_std = r7_win.std(axis=-1)
        r7_med = np.median(r7_win, axis=-1)
        r14_mean = sw14[:, valid_t - 14].mean(axis=-1)
        r28_mean = sw28[:, valid_t - 28].mean(axis=-1)
        r56_mean = sw56[:, valid_t - 56].mean(axis=-1)

        dow_4w = (
            Y_mat[:, valid_t - 7]
            + Y_mat[:, valid_t - 14]
            + Y_mat[:, valid_t - 21]
            + Y_mat[:, valid_t - 28]
        ) * 0.25
        dow_8w = (
            dow_4w * 4.0
            + Y_mat[:, valid_t - 35]
            + Y_mat[:, valid_t - 42]
            + Y_mat[:, valid_t - 49]
            + Y_mat[:, valid_t - 56]
        ) * 0.125

        lag_cols["rec_roll_mean_3"] = r3_mean.reshape(-1).astype(np.float32)
        lag_cols["rec_roll_mean_7"] = r7_mean.reshape(-1).astype(np.float32)
        lag_cols["rec_roll_std_7"] = r7_std.reshape(-1).astype(np.float32)
        lag_cols["rec_roll_median_7"] = r7_med.reshape(-1).astype(np.float32)
        lag_cols["rec_roll_mean_14"] = r14_mean.reshape(-1).astype(np.float32)
        lag_cols["rec_roll_mean_28"] = r28_mean.reshape(-1).astype(np.float32)
        lag_cols["rec_roll_mean_56"] = r56_mean.reshape(-1).astype(np.float32)
        lag_cols["rec_same_dow_4w"] = dow_4w.reshape(-1).astype(np.float32)
        lag_cols["rec_same_dow_8w"] = dow_8w.reshape(-1).astype(np.float32)
        lag_cols["rec_trend_7_28"] = (r7_mean - r28_mean).reshape(-1).astype(np.float32)

        if self._has_yoy_:
            lag364_mat = np.full((n_series, n_valid), np.nan, dtype=np.float32)
            yoy_cur7_mat = np.full((n_series, n_valid), np.nan, dtype=np.float32)
            yoy_delta_mat = np.zeros((n_series, n_valid), dtype=np.float32)

            ok364 = valid_t >= 364
            lag364_mat[:, ok364] = Y_mat[:, valid_t[ok364] - 364]

            ok381 = valid_t >= 381
            if np.any(ok381):
                vt_yoy = valid_t[ok381]
                cur7_vals = sw7[:, vt_yoy - 367].mean(axis=-1)
                prev14_vals = sw14[:, vt_yoy - 381].mean(axis=-1)
                yoy_cur7_mat[:, ok381] = cur7_vals
                yoy_delta_mat[:, ok381] = cur7_vals - prev14_vals

            lag_cols["rec_lag_364"] = lag364_mat.reshape(-1)
            lag_cols["rec_yoy_roll_7"] = yoy_cur7_mat.reshape(-1)
            lag_cols["rec_yoy_seasonal_delta"] = yoy_delta_mat.reshape(-1)
            lag_cols["rec_yoy_projected"] = (r14_mean + yoy_delta_mat).reshape(-1).astype(np.float32)

        if self._has_lag728_:
            lag728_mat = np.full((n_series, n_valid), np.nan, dtype=np.float32)
            ok728 = valid_t >= 728
            if np.any(ok728):
                lag728_mat[:, ok728] = Y_mat[:, valid_t[ok728] - 728]
            lag_cols["rec_lag_728"] = lag728_mat.reshape(-1)

        lag1_mat = Y_mat[:, valid_t - 1]
        store_lag1 = np.zeros_like(lag1_mat, dtype=np.float32)
        fam_lag1 = np.zeros_like(lag1_mat, dtype=np.float32)
        for s_idx in range(self._n_stores_):
            mask = store_inv == s_idx
            store_lag1[mask] = lag1_mat[mask].mean(axis=0)
        for f_idx in range(self._n_families_):
            mask = family_inv == f_idx
            fam_lag1[mask] = lag1_mat[mask].mean(axis=0)

        lag_cols["rec_store_lag1_mean"] = store_lag1.reshape(-1)
        lag_cols["rec_family_lag1_mean"] = fam_lag1.reshape(-1)
        lag_cols["series_hist_mean"] = np.repeat(self._series_mean_, n_valid)
        lag_cols["series_hist_std"] = np.repeat(self._series_std_, n_valid)
        lag_cols["series_hist_max"] = np.repeat(self._series_max_, n_valid)
        lag_cols["series_zero_rate"] = np.repeat(self._series_zero_rate_, n_valid)
        lag_cols["series_promo_lift"] = np.repeat(self._series_promo_lift_, n_valid)

        dow_prof_expanded = dow_prof_mat[:, valid_dows].reshape(-1)
        dow_prof35_expanded = dow_prof35_mat[:, valid_dows].reshape(-1)
        lag_cols["series_dow_profile_180d"] = dow_prof_expanded
        lag_cols["series_dow_profile_35d"] = dow_prof35_expanded
        lag_cols["series_dow_diff"] = (dow_prof_expanded - lag_cols["series_hist_mean"]).astype(np.float32)

        valid_dates = dates[valid_t]
        date_mask = y_sorted.index.get_level_values(-1).isin(valid_dates)
        self._x_cols_ = [c for c in X_sorted.columns if c != VALID_ROW_COL]
        X_valid = X_sorted.loc[date_mask, self._x_cols_].reset_index(drop=True)

        if "has_promo" in X_valid.columns:
            lag_cols["promo_expected_y"] = (
                dow_prof_expanded + X_valid["has_promo"].to_numpy(dtype=np.float32) * lag_cols["series_promo_lift"]
            ).astype(np.float32)

        row_keep = V_mat[:, valid_t].reshape(-1)
        rec_df = pd.DataFrame(lag_cols)
        X_train_tab = pd.concat([X_valid, rec_df], axis=1).loc[row_keep]
        self._feature_names_ = list(X_train_tab.columns)
        y_train_tab = Y_mat[:, valid_t].reshape(-1)[row_keep]

        est = self.estimator if self.estimator is not None else LGBMRegressor(n_estimators=800, verbose=-1)
        self.estimator_ = clone(est)

        if self.recency_decay > 0:
            date_weights_1d = _compute_recency_weights(valid_dates, self.recency_decay)
            sw_all = np.tile(date_weights_1d, n_series)[row_keep]
            self.estimator_.fit(X_train_tab, y_train_tab, sample_weight=sw_all)
        else:
            self.estimator_.fit(X_train_tab, y_train_tab)
        return self

    def _predict(self, fh: ForecastingHorizon, X=None):
        fh_rel = fh.to_relative(self.cutoff)
        max_step = int(max(fh_rel))
        cutoff_ts = pd.Timestamp(self.cutoff[0] if isinstance(self.cutoff, pd.Index) else self.cutoff)

        buf = self._last_buffer_.copy()
        step_preds: dict[int, np.ndarray] = {}

        for step in range(1, max_step + 1):
            cur_date = cutoff_ts + pd.Timedelta(days=step)
            cur_dow = int(cur_date.dayofweek)
            step_idx = pd.MultiIndex.from_tuples(
                [p + (cur_date,) for p in self._pairs_],
                names=self._index_names_,
            )
            X_step_raw = X.reindex(step_idx)[self._x_cols_].reset_index(drop=True)
            step_feats = self._extract_step_features_from_buffer(buf)
            step_feats["series_hist_mean"] = self._series_mean_
            step_feats["series_hist_std"] = self._series_std_
            step_feats["series_hist_max"] = self._series_max_
            step_feats["series_zero_rate"] = self._series_zero_rate_
            step_feats["series_promo_lift"] = self._series_promo_lift_
            dow_p = self._dow_prof_mat_[:, cur_dow]
            dow_p35 = self._dow_prof35_mat_[:, cur_dow]
            step_feats["series_dow_profile_180d"] = dow_p
            step_feats["series_dow_profile_35d"] = dow_p35
            step_feats["series_dow_diff"] = (dow_p - self._series_mean_).astype(np.float32)
            if "has_promo" in X_step_raw.columns:
                step_feats["promo_expected_y"] = (
                    dow_p + X_step_raw["has_promo"].to_numpy(dtype=np.float32) * self._series_promo_lift_
                ).astype(np.float32)

            X_step = pd.concat([X_step_raw, pd.DataFrame(step_feats)], axis=1)[self._feature_names_]
            y_hat = np.asarray(self.estimator_.predict(X_step), dtype=np.float32)
            y_hat = np.clip(y_hat, 0.0, None)
            y_hat = np.where(self._series_all_max_ <= 1e-8, 0.0, y_hat)
            no_promo_step = (X_step_raw["has_promo"].to_numpy() <= 0) if "has_promo" in X_step_raw.columns else True
            y_hat = np.where((self._series_max_ <= 1e-8) & no_promo_step, 0.0, y_hat)
            if "is_dec25" in X_step_raw.columns:
                y_hat = np.where(X_step_raw["is_dec25"].to_numpy() == 1, 0.0, y_hat)

            step_preds[step] = y_hat
            buf = np.concatenate([buf[:, 1:], y_hat[:, None]], axis=1)

        fh_abs = fh.to_absolute_index(self.cutoff)
        out_records = []
        for s_i, pair in enumerate(self._pairs_):
            for step, d in zip(fh_rel, fh_abs):
                out_records.append((pair[0], pair[1], d, float(step_preds[int(step)][s_i])))

        out_df = pd.DataFrame(
            out_records,
            columns=[self._index_names_[0], self._index_names_[1], self._index_names_[2], self._target_col_],
        ).set_index(self._index_names_)
        return out_df


class PanelByFamilyForecaster(BaseForecaster):
    """Forecaster phân rã theo từng nhóm sản phẩm (`family`) chuẩn `sktime` (`BaseForecaster`).

    Huấn luyện 33 mô hình chuyên biệt (mỗi `family` 1 mô hình trên toàn bộ 54 cửa hàng),
    giúp từng ngành hàng học riêng quy luật thứ trong tuần, độ nhạy khuyến mãi và chu kỳ mùa vụ
    mà không bị nhiễu chéo bởi các ngành hàng khác.
    """

    _tags = {
        "scitype:y": "univariate",
        "y_inner_mtype": ["pd_multiindex_hier"],
        "X_inner_mtype": ["pd_multiindex_hier"],
        "ignores-exogenous-X": False,
        "capability:exogenous": True,
        "requires-fh-in-fit": False,
        "capability:missing_values": True,
    }

    def __init__(self, base_forecaster: BaseForecaster | None = None):
        self.base_forecaster = base_forecaster
        super().__init__()

    def _fit(self, y, X=None, fh=None):
        self._target_col_ = y.columns[0]
        self._index_names_ = list(y.index.names)
        self._families_ = list(y.index.get_level_values(1).unique())
        self._family_models_: dict[object, BaseForecaster | None] = {}

        template = (
            self.base_forecaster
            if self.base_forecaster is not None
            else PanelRecursiveGlobalForecaster(
                estimator=LGBMRegressor(n_estimators=550, learning_rate=0.035, num_leaves=31, verbose=-1, n_jobs=-1)
            )
        )

        fam_level_y = y.index.get_level_values(1)
        fam_level_x = X.index.get_level_values(1) if X is not None else None

        for fam in self._families_:
            yf = y.loc[fam_level_y == fam]
            if float(yf[self._target_col_].max()) <= 1e-8:
                self._family_models_[fam] = None
            else:
                Xf = X.loc[fam_level_x == fam] if X is not None else None
                fc = template.clone()
                fc.fit(y=yf, X=Xf, fh=fh)
                self._family_models_[fam] = fc
        return self

    def _predict(self, fh: ForecastingHorizon, X=None):
        fh_abs = fh.to_absolute_index(self.cutoff)
        fam_level_x = X.index.get_level_values(1) if X is not None else None
        preds_list = []

        for fam in self._families_:
            fc = self._family_models_[fam]
            Xf = X.loc[fam_level_x == fam] if X is not None else None
            if fc is None:
                if Xf is not None:
                    pf = pd.DataFrame({self._target_col_: np.zeros(len(Xf), dtype=np.float64)}, index=Xf.index)
                else:
                    stores = self._y.index.get_level_values(0).unique()
                    idx_f = pd.MultiIndex.from_product([stores, [fam], fh_abs], names=self._index_names_)
                    pf = pd.DataFrame({self._target_col_: np.zeros(len(idx_f), dtype=np.float64)}, index=idx_f)
            else:
                pf = fc.predict(fh=fh, X=Xf)
            preds_list.append(pf)

        return pd.concat(preds_list, axis=0).sort_index()


class PanelHorizonEnsembleForecaster(BaseForecaster):
    """EnsembleForecaster nâng cao chuẩn `sktime` cho phép phân bổ trọng số riêng theo chặng chân trời.

    - Chặng ngắn hạn (`h <= split_step`, mặc định `h = 1..7`): dùng trọng số `weights_early` (ưu tiên nhánh Recursive).
    - Chặng dài hạn (`h > split_step`, mặc định `h = 8..16`): dùng trọng số `weights_late` (tăng tỷ trọng nhánh Multi-Direct).
    """

    _tags = {
        "scitype:y": "univariate",
        "y_inner_mtype": ["pd_multiindex_hier"],
        "X_inner_mtype": ["pd_multiindex_hier"],
        "ignores-exogenous-X": False,
        "capability:exogenous": True,
        "requires-fh-in-fit": False,
        "capability:missing_values": True,
    }

    def __init__(
        self,
        forecasters: list[tuple[str, BaseForecaster]],
        weights_early: list[float] | None = None,
        weights_late: list[float] | None = None,
        split_step: int = 7,
    ):
        self.forecasters = forecasters
        self.weights_early = weights_early
        self.weights_late = weights_late
        self.split_step = split_step
        super().__init__()

    def _fit(self, y, X=None, fh=None):
        self._target_col_ = y.columns[0]
        self.forecasters_ = []
        for name, f in self.forecasters:
            fc = f.clone()
            fc.fit(y=y, X=X, fh=fh)
            self.forecasters_.append((name, fc))
        return self

    def _predict(self, fh: ForecastingHorizon, X=None):
        k = len(self.forecasters_)
        w_early = (
            np.asarray(self.weights_early, dtype=np.float64)
            if self.weights_early is not None
            else np.full(k, 1.0 / k)
        )
        w_late = (
            np.asarray(self.weights_late, dtype=np.float64)
            if self.weights_late is not None
            else w_early.copy()
        )
        w_early = w_early / w_early.sum()
        w_late = w_late / w_late.sum()

        preds_list = [fc.predict(fh=fh, X=X) for _, fc in self.forecasters_]
        base_idx = preds_list[0].index
        pred_mat = np.column_stack([p.reindex(base_idx)[self._target_col_].to_numpy(dtype=np.float64) for p in preds_list])

        fh_rel = np.asarray(fh.to_relative(self.cutoff), dtype=int)
        fh_abs = fh.to_absolute_index(self.cutoff)
        early_dates = {d for s, d in zip(fh_rel, fh_abs) if s <= self.split_step}

        is_early = np.asarray(base_idx.get_level_values(-1).isin(early_dates), dtype=bool)
        blended = np.where(is_early, pred_mat @ w_early, pred_mat @ w_late)
        return pd.DataFrame({self._target_col_: blended}, index=base_idx)


def _make_datetime_transformer() -> DateTimeFeatures:
    """Tạo bộ trích xuất đặc trưng thời gian chuẩn của `sktime`."""
    return DateTimeFeatures(
        manual_selection=["day_of_week", "day_of_month", "day_of_year", "month_of_year", "is_weekend"],
        keep_original_columns=True,
    )


def _default_lgbm_params(**overrides) -> dict:
    params = {
        "n_estimators": 950,
        "learning_rate": 0.035,
        "num_leaves": 95,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "min_child_samples": 35,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    params.update(overrides)
    return params


def _default_xgb_params(**overrides) -> dict:
    params = {
        "n_estimators": 800,
        "learning_rate": 0.035,
        "max_depth": 8,
        "subsample": 0.8,
        "colsample_bytree": 0.75,
        "min_child_weight": 25,
        "reg_alpha": 0.5,
        "reg_lambda": 1.5,
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": -1,
    }
    params.update(overrides)
    return params


def _default_catboost_params(**overrides) -> dict:
    params = {
        "iterations": 1100,
        "learning_rate": 0.055,
        "depth": 8,
        "l2_leaf_reg": 5.0,
        "random_seed": 42,
        "thread_count": -1,
        "verbose": 0,
        "allow_writing_files": False,
    }
    params.update(overrides)
    return params


def make_seasonal_naive_forecaster(sp: int = 7, window_weeks: int = 1) -> TransformedTargetForecaster:
    """Xây dựng mô hình Baseline Seasonal Naive trên miền `log1p(sales)`."""
    return TransformedTargetForecaster(
        steps=[
            ("log1p", PanelLog1pTransformer()),
            ("naive", PanelSeasonalNaiveForecaster(sp=sp, window_weeks=window_weeks)),
        ]
    )


def make_direct_lgbm_pipeline(**lgbm_kwargs) -> ForecastingPipeline:
    """Pipeline 4-Band Multi-Horizon Direct Global LightGBM."""
    est = LGBMRegressor(**_default_lgbm_params(**lgbm_kwargs))
    return ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            (
                "forecaster",
                PanelMultiHorizonDirectForecaster(
                    estimator=est,
                    bands=((1, 3, 3), (4, 7, 7), (8, 12, 12), (13, 16, 16)),
                ),
            ),
        ]
    )


def make_direct_lgbm_forecaster(**lgbm_kwargs) -> TransformedTargetForecaster:
    return TransformedTargetForecaster(
        steps=[
            ("log1p", PanelLog1pTransformer()),
            ("pipeline", make_direct_lgbm_pipeline(**lgbm_kwargs)),
        ]
    )


def make_direct_xgb_pipeline(**xgb_kwargs) -> ForecastingPipeline:
    """Pipeline 3-Band Multi-Horizon Direct Global XGBoost."""
    est = XGBRegressor(**_default_xgb_params(**xgb_kwargs))
    return ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            (
                "forecaster",
                PanelMultiHorizonDirectForecaster(
                    estimator=est,
                    bands=((1, 7, 7), (8, 14, 14), (15, 16, 16)),
                ),
            ),
        ]
    )


def make_direct_xgb_forecaster(**xgb_kwargs) -> TransformedTargetForecaster:
    return TransformedTargetForecaster(
        steps=[
            ("log1p", PanelLog1pTransformer()),
            ("pipeline", make_direct_xgb_pipeline(**xgb_kwargs)),
        ]
    )


def make_recursive_lgbm_pipeline(**lgbm_kwargs) -> ForecastingPipeline:
    kw = {"random_state": 123}
    kw.update(lgbm_kwargs)
    est = LGBMRegressor(**_default_lgbm_params(**kw))
    return ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            ("forecaster", PanelRecursiveGlobalForecaster(estimator=est)),
        ]
    )


def make_recursive_lgbm_forecaster(**lgbm_kwargs) -> TransformedTargetForecaster:
    return TransformedTargetForecaster(
        steps=[
            ("log1p", PanelLog1pTransformer()),
            ("pipeline", make_recursive_lgbm_pipeline(**lgbm_kwargs)),
        ]
    )


def make_recursive_xgb_pipeline(**xgb_kwargs) -> ForecastingPipeline:
    kw = {"random_state": 123}
    kw.update(xgb_kwargs)
    est = XGBRegressor(**_default_xgb_params(**kw))
    return ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            ("forecaster", PanelRecursiveGlobalForecaster(estimator=est)),
        ]
    )


def make_recursive_xgb_forecaster(**xgb_kwargs) -> TransformedTargetForecaster:
    return TransformedTargetForecaster(
        steps=[
            ("log1p", PanelLog1pTransformer()),
            ("pipeline", make_recursive_xgb_pipeline(**xgb_kwargs)),
        ]
    )


def make_recursive_catboost_pipeline(**cb_kwargs) -> ForecastingPipeline:
    """Pipeline Recursive Global CatBoost (cây quyết định đối xứng Oblivious Trees)."""
    est = CatBoostRegressor(**_default_catboost_params(**cb_kwargs))
    return ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            ("forecaster", PanelRecursiveGlobalForecaster(estimator=est)),
        ]
    )


def make_recursive_catboost_forecaster(**cb_kwargs) -> TransformedTargetForecaster:
    return TransformedTargetForecaster(
        steps=[
            ("log1p", PanelLog1pTransformer()),
            ("pipeline", make_recursive_catboost_pipeline(**cb_kwargs)),
        ]
    )


def make_by_family_lgbm_forecaster(**lgbm_kwargs) -> TransformedTargetForecaster:
    """Mô hình sktime chuyên biệt 33 ngành hàng dùng LightGBM (`PanelByFamilyForecaster`)."""
    params = {
        "n_estimators": 550,
        "learning_rate": 0.035,
        "num_leaves": 31,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "min_child_samples": 25,
        "reg_alpha": 0.5,
        "reg_lambda": 1.5,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    params.update(lgbm_kwargs)
    base_fc = PanelRecursiveGlobalForecaster(estimator=LGBMRegressor(**params))
    pipe = ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            ("by_family", PanelByFamilyForecaster(base_forecaster=base_fc)),
        ]
    )
    return TransformedTargetForecaster(steps=[("log1p", PanelLog1pTransformer()), ("pipeline", pipe)])


def make_by_family_scaled_lgbm_forecaster(
    lags: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 14, 21, 28, 56),
    use_yearly_lag: bool = True,
    recency_decay: float = 0.65,
    **lgbm_kwargs,
) -> TransformedTargetForecaster:
    """Mô hình By-Family LightGBM kết hợp chuẩn hóa MinMax `[0, 1]` theo từng chuỗi sau `log1p`."""
    params = {
        "n_estimators": 550,
        "learning_rate": 0.035,
        "num_leaves": 31,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "min_child_samples": 25,
        "reg_alpha": 0.5,
        "reg_lambda": 1.5,
        "random_state": 108,
        "n_jobs": -1,
        "verbose": -1,
    }
    params.update(lgbm_kwargs)
    base_fc = PanelRecursiveGlobalForecaster(
        estimator=LGBMRegressor(**params),
        lags=lags,
        use_yearly_lag=use_yearly_lag,
        recency_decay=recency_decay,
    )
    pipe = ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            ("by_family", PanelByFamilyForecaster(base_forecaster=base_fc)),
        ]
    )
    return TransformedTargetForecaster(steps=[("log1p_scaled", PanelLog1pScaledTransformer()), ("pipeline", pipe)])


def make_by_family_scaled_xgb_forecaster(
    lags: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 14, 21, 28, 56),
    use_yearly_lag: bool = True,
    recency_decay: float = 0.65,
    **xgb_kwargs,
) -> TransformedTargetForecaster:
    """Mô hình By-Family XGBoost kết hợp chuẩn hóa MinMax `[0, 1]` theo từng chuỗi sau `log1p`."""
    params = {
        "n_estimators": 500,
        "learning_rate": 0.035,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.75,
        "min_child_weight": 15,
        "reg_alpha": 0.5,
        "reg_lambda": 1.5,
        "tree_method": "hist",
        "random_state": 108,
        "n_jobs": -1,
    }
    params.update(xgb_kwargs)
    base_fc = PanelRecursiveGlobalForecaster(
        estimator=XGBRegressor(**params),
        lags=lags,
        use_yearly_lag=use_yearly_lag,
        recency_decay=recency_decay,
    )
    pipe = ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            ("by_family", PanelByFamilyForecaster(base_forecaster=base_fc)),
        ]
    )
    return TransformedTargetForecaster(steps=[("log1p_scaled", PanelLog1pScaledTransformer()), ("pipeline", pipe)])


def make_by_family_xgb_forecaster(**xgb_kwargs) -> TransformedTargetForecaster:
    """Mô hình sktime chuyên biệt 33 ngành hàng dùng XGBoost (`PanelByFamilyForecaster`)."""
    params = {
        "n_estimators": 500,
        "learning_rate": 0.035,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.75,
        "min_child_weight": 15,
        "reg_alpha": 0.5,
        "reg_lambda": 1.5,
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": -1,
    }
    params.update(xgb_kwargs)
    base_fc = PanelRecursiveGlobalForecaster(estimator=XGBRegressor(**params))
    pipe = ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            ("by_family", PanelByFamilyForecaster(base_forecaster=base_fc)),
        ]
    )
    return TransformedTargetForecaster(steps=[("log1p", PanelLog1pTransformer()), ("pipeline", pipe)])


def make_by_family_catboost_forecaster(**cb_kwargs) -> TransformedTargetForecaster:
    """Mô hình sktime chuyên biệt 33 ngành hàng dùng CatBoost (`PanelByFamilyForecaster`)."""
    params = {
        "iterations": 650,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 5.0,
        "random_seed": 42,
        "thread_count": -1,
        "verbose": 0,
        "allow_writing_files": False,
    }
    params.update(cb_kwargs)
    base_fc = PanelRecursiveGlobalForecaster(estimator=CatBoostRegressor(**params))
    pipe = ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            ("by_family", PanelByFamilyForecaster(base_forecaster=base_fc)),
        ]
    )
    return TransformedTargetForecaster(steps=[("log1p", PanelLog1pTransformer()), ("pipeline", pipe)])


def make_by_family_direct_lgbm_forecaster(**lgbm_kwargs) -> TransformedTargetForecaster:
    """Mô hình sktime chuyên biệt 33 ngành × 3 chặng Multi-Horizon Direct dùng LightGBM."""
    params = {
        "n_estimators": 500,
        "learning_rate": 0.035,
        "num_leaves": 31,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "min_child_samples": 25,
        "reg_alpha": 0.5,
        "reg_lambda": 1.5,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    params.update(lgbm_kwargs)
    base_fc = PanelMultiHorizonDirectForecaster(
        estimator=LGBMRegressor(**params),
        bands=((1, 4, 4), (5, 10, 10), (11, 16, 16)),
        recency_decay=0.80,
    )
    pipe = ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            ("by_family_direct", PanelByFamilyForecaster(base_forecaster=base_fc)),
        ]
    )
    return TransformedTargetForecaster(steps=[("log1p", PanelLog1pTransformer()), ("pipeline", pipe)])


class WeightedARXRidgeRegressor(BaseEstimator, RegressorMixin):
    """Bộ hồi quy tuyến tính ARX Ridge có One-Hot Fixed Effects cho cửa hàng/thứ/tháng và trọng số thời gian."""

    _CAT_CANDIDATES = ("store_code", "day_of_week", "month_of_year")

    def __init__(self, alpha: float = 50.0):
        self.alpha = alpha

    def fit(self, X, y, sample_weight=None):
        if isinstance(X, pd.DataFrame):
            cat_cols = [c for c in self._CAT_CANDIDATES if c in X.columns]
            num_cols = [c for c in X.columns if c not in cat_cols]
            self.preproc_ = ColumnTransformer(
                transformers=[
                    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                    (
                        "num",
                        Pipeline(
                            [
                                ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                                ("sc", StandardScaler()),
                            ]
                        ),
                        num_cols,
                    ),
                ]
            )
            Xt = self.preproc_.fit_transform(X)
        else:
            self.preproc_ = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("sc", StandardScaler()),
                ]
            )
            Xt = self.preproc_.fit_transform(X)

        self.ridge_ = Ridge(alpha=self.alpha, random_state=42)
        self.ridge_.fit(Xt, y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        Xt = self.preproc_.transform(X)
        return self.ridge_.predict(Xt)


def make_by_family_ridge_forecaster(alpha: float = 50.0, recency_decay: float = 0.85) -> TransformedTargetForecaster:
    """Mô hình sktime chuyên biệt 33 ngành hàng dùng hồi quy tuyến tính ARX Ridge (khác họ cây GBDT)."""
    base_fc = PanelRecursiveGlobalForecaster(
        estimator=WeightedARXRidgeRegressor(alpha=alpha),
        recency_decay=recency_decay,
    )
    pipe = ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            ("by_family_ridge", PanelByFamilyForecaster(base_forecaster=base_fc)),
        ]
    )
    return TransformedTargetForecaster(steps=[("log1p", PanelLog1pTransformer()), ("pipeline", pipe)])


def make_by_family_direct_xgb_forecaster(**xgb_kwargs) -> TransformedTargetForecaster:
    """Mô hình sktime chuyên biệt 33 ngành × 3 chặng Multi-Horizon Direct dùng XGBoost."""
    params = {
        "n_estimators": 450,
        "learning_rate": 0.035,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.75,
        "min_child_weight": 15,
        "reg_alpha": 0.5,
        "reg_lambda": 1.5,
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": -1,
    }
    params.update(xgb_kwargs)
    base_fc = PanelMultiHorizonDirectForecaster(
        estimator=XGBRegressor(**params),
        bands=((1, 4, 4), (5, 10, 10), (11, 16, 16)),
        recency_decay=0.80,
    )
    pipe = ForecastingPipeline(
        steps=[
            ("dt_features", _make_datetime_transformer()),
            ("by_family_direct", PanelByFamilyForecaster(base_forecaster=base_fc)),
        ]
    )
    return TransformedTargetForecaster(steps=[("log1p", PanelLog1pTransformer()), ("pipeline", pipe)])


def make_sktime_ensemble_forecaster(
    weights_early: list[float] | None = None,
    weights_late: list[float] | None = None,
    lgbm_kwargs: dict | None = None,
    xgb_kwargs: dict | None = None,
    rec_lgbm_kwargs: dict | None = None,
    rec_xgb_kwargs: dict | None = None,
    rec_cb_kwargs: dict | None = None,
) -> TransformedTargetForecaster:
    """Mô hình kết hợp 5 nhánh đa họ thuật toán (`LightGBM + XGBoost + CatBoost`) theo chặng chân trời (v4)."""
    if weights_early is None:
        weights_early = [0.24, 0.34, 0.18, 0.12, 0.12]
    if weights_late is None:
        weights_late = [0.18, 0.27, 0.15, 0.18, 0.22]

    ensemble = PanelHorizonEnsembleForecaster(
        forecasters=[
            ("recursive_lgbm", make_recursive_lgbm_pipeline(**(rec_lgbm_kwargs or {}))),
            ("recursive_xgb", make_recursive_xgb_pipeline(**(rec_xgb_kwargs or {}))),
            ("recursive_catboost", make_recursive_catboost_pipeline(**(rec_cb_kwargs or {}))),
            ("multi_direct_lgbm", make_direct_lgbm_pipeline(**(lgbm_kwargs or {}))),
            ("multi_direct_xgb", make_direct_xgb_pipeline(**(xgb_kwargs or {}))),
        ],
        weights_early=weights_early,
        weights_late=weights_late,
        split_step=7,
    )
    return TransformedTargetForecaster(
        steps=[
            ("log1p", PanelLog1pTransformer()),
            ("ensemble", ensemble),
        ]
    )


def align_predictions_to_split(y_pred: pd.DataFrame, split_df: pd.DataFrame) -> pd.DataFrame:
    """Ghép dự báo dạng `pd_multiindex_hier` của sktime về đúng thứ tự `id` của tập dữ liệu gốc."""
    pred_flat = y_pred.reset_index()
    pred_flat.columns = ["store_nbr", "family", "date", "sales_pred"]
    pred_flat["date"] = pd.to_datetime(pred_flat["date"])

    out = split_df[["id", "date", "store_nbr", "family"]].copy()
    out["date_dt"] = pd.to_datetime(out["date"])
    out = out.merge(
        pred_flat,
        left_on=["store_nbr", "family", "date_dt"],
        right_on=["store_nbr", "family", "date"],
        how="left",
        suffixes=("", "_p"),
    )
    preds = np.clip(out["sales_pred"].fillna(0.0).to_numpy(dtype=np.float64), 0.0, None)

    result = pd.DataFrame({"id": out["id"].to_numpy(), "sales": preds})
    if "sales" in split_df.columns:
        result["y_true"] = split_df["sales"].to_numpy(dtype=np.float64)
    return result


def evaluate_predictions(y_pred: pd.DataFrame, split_df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Tính điểm RMSLE và trả về bảng dự báo đã căn chỉnh theo `id`."""
    aligned = align_predictions_to_split(y_pred, split_df)
    if "y_true" not in aligned.columns:
        raise ValueError("split_df không chứa cột `sales` để tính RMSLE.")
    score = rmsle(aligned["y_true"].to_numpy(), aligned["sales"].to_numpy())
    return score, aligned[["id", "sales"]]
