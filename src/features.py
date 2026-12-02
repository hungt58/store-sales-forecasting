"""Tiền xử lý dữ liệu chuỗi thời gian đa cấp (Hierarchical/Panel) chuẩn sktime (v4)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sktime.forecasting.base import ForecastingHorizon
from sktime.transformations.base import BaseTransformer

EARTHQUAKE_START = "2016-04-16"
EARTHQUAKE_END = "2016-05-16"
VALID_ROW_COL = "_valid_train_row"

_CACHED_RAW_PRE2015: pd.DataFrame | None = None


def load_splits(data_dir: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Đọc các tập dữ liệu train_split, validate_split và test_split (tự động cắt từ train.csv nếu chưa có file split)."""
    data_path = Path(data_dir)
    if (data_path / "train_split.csv").exists():
        train_df = pd.read_csv(data_path / "train_split.csv")
        val_df = pd.read_csv(data_path / "validate_split.csv")
        test_df = pd.read_csv(data_path / "test_split.csv")
        return train_df, val_df, test_df

    raw = pd.read_csv(
        data_path / "train.csv",
        usecols=["id", "date", "store_nbr", "family", "sales", "onpromotion"],
    )
    train_df = raw[(raw["date"] >= "2015-06-01") & (raw["date"] <= "2017-07-14")].reset_index(drop=True)
    val_df = raw[(raw["date"] >= "2017-07-15") & (raw["date"] <= "2017-07-30")].reset_index(drop=True)
    test_df = raw[(raw["date"] >= "2017-07-31") & (raw["date"] <= "2017-08-15")].reset_index(drop=True)
    return train_df, val_df, test_df


def _load_warmup_history_2014(
    data_dir: str | Path,
    warmup_start: str = "2014-05-01",
    before_date: pd.Timestamp | None = None,
) -> pd.DataFrame | None:
    """Đọc giai đoạn mồi lịch sử 2014–05/2015 từ `train.csv` (nếu có) để điền đầy đủ các độ trễ YoY 364–381 ngày."""
    global _CACHED_RAW_PRE2015
    raw_path = Path(data_dir) / "train.csv"
    if not raw_path.exists():
        return None
    if _CACHED_RAW_PRE2015 is None:
        raw = pd.read_csv(
            raw_path,
            usecols=["date", "store_nbr", "family", "sales", "onpromotion"],
            dtype={"store_nbr": "int16", "sales": "float32", "onpromotion": "int32"},
        )
        raw = raw[(raw["date"] >= warmup_start) & (raw["date"] < "2015-06-01")].copy()
        raw["date"] = pd.to_datetime(raw["date"])
        _CACHED_RAW_PRE2015 = raw
    df = _CACHED_RAW_PRE2015
    if before_date is not None:
        df = df[df["date"] < before_date]
    return df.copy() if len(df) > 0 else None


def load_auxiliary_tables(data_dir: str | Path = "data") -> dict[str, pd.DataFrame | None]:
    """Đọc 4 bảng dữ liệu phụ của cuộc thi (nếu có trong thư mục `data_dir`)."""
    data_path = Path(data_dir)
    aux: dict[str, pd.DataFrame | None] = {
        "stores": None,
        "holidays": None,
        "oil": None,
        "transactions": None,
    }
    mapping = {
        "stores": "stores.csv",
        "holidays": "holidays_events.csv",
        "oil": "oil.csv",
        "transactions": "transactions.csv",
    }
    for key, fname in mapping.items():
        fpath = data_path / fname
        if fpath.exists():
            aux[key] = pd.read_csv(fpath)
    return aux


def _build_store_date_context(
    stores_list: list[int],
    all_dates: pd.DatetimeIndex,
    max_train_date: pd.Timestamp,
    aux: dict[str, pd.DataFrame | None],
) -> pd.DataFrame:
    """Xây dựng bảng đặc trưng cấp `(store_nbr, date)` từ `stores`, `holidays_events`, `oil`, `transactions`."""
    sd_idx = pd.MultiIndex.from_product([stores_list, all_dates], names=["store_nbr", "date"])
    ctx = pd.DataFrame(index=sd_idx)

    # 1. Thông tin tĩnh của cửa hàng (stores.csv) + phân vùng địa lý Sierra (mùa tựu trường tháng 8)
    stores_df = aux.get("stores")
    sierra_states = {
        "Pichincha",
        "Azuay",
        "Tungurahua",
        "Chimborazo",
        "Cotopaxi",
        "Imbabura",
        "Loja",
        "Bolivar",
    }
    if stores_df is not None:
        st = stores_df.copy()
        city_cats = {c: i for i, c in enumerate(sorted(st["city"].unique()))}
        state_cats = {s: i for i, s in enumerate(sorted(st["state"].unique()))}
        type_cats = {t: i for i, t in enumerate(sorted(st["type"].unique()))}
        st["city_code"] = st["city"].map(city_cats).astype(np.int16)
        st["state_code"] = st["state"].map(state_cats).astype(np.int16)
        st["store_type_code"] = st["type"].map(type_cats).astype(np.int8)
        st["cluster_code"] = st["cluster"].astype(np.int16)
        st["is_sierra"] = st["state"].isin(sierra_states).astype(np.int8)
        st_indexed = st.set_index("store_nbr")

        s_level = sd_idx.get_level_values("store_nbr")
        for col in ["city_code", "state_code", "store_type_code", "cluster_code", "is_sierra"]:
            ctx[col] = st_indexed[col].reindex(s_level).fillna(-1).to_numpy()
        store_city_series = st_indexed["city"].reindex(s_level).to_numpy()
        store_state_series = st_indexed["state"].reindex(s_level).to_numpy()
    else:
        store_city_series = None
        store_state_series = None

    # 2. Lịch lễ Quốc gia / Khu vực / Địa phương (holidays_events.csv)
    hol_df = aux.get("holidays")
    if hol_df is not None:
        hol = hol_df.copy()
        hol["date"] = pd.to_datetime(hol["date"])

        off_types = {"Holiday", "Transfer", "Bridge", "Additional"}
        eff_off = hol[(~hol["transferred"]) & (hol["type"].isin(off_types))]

        nat_dates = set(eff_off[eff_off["locale"] == "National"]["date"])
        work_dates = set(hol[hol["type"] == "Work Day"]["date"])
        event_dates = set(
            hol[(hol["type"] == "Event") & (~hol["description"].astype(str).str.startswith("Terremoto"))]["date"]
        )

        d_level = sd_idx.get_level_values("date")
        is_nat = np.asarray(d_level.isin(nat_dates), dtype=np.int8)
        is_work = np.asarray(d_level.isin(work_dates), dtype=np.int8)
        is_event = np.asarray(d_level.isin(event_dates), dtype=np.int8)

        is_reg = np.zeros(len(sd_idx), dtype=np.int8)
        is_loc = np.zeros(len(sd_idx), dtype=np.int8)
        if store_state_series is not None:
            reg_pairs = set(
                zip(
                    eff_off[eff_off["locale"] == "Regional"]["date"],
                    eff_off[eff_off["locale"] == "Regional"]["locale_name"],
                )
            )
            loc_pairs = set(
                zip(
                    eff_off[eff_off["locale"] == "Local"]["date"],
                    eff_off[eff_off["locale"] == "Local"]["locale_name"],
                )
            )
            if reg_pairs:
                reg_df = pd.DataFrame({"date": d_level, "state": store_state_series})
                is_reg = reg_df.set_index(["date", "state"]).index.isin(reg_pairs).astype(np.int8)
            if loc_pairs:
                loc_df = pd.DataFrame({"date": d_level, "city": store_city_series})
                is_loc = loc_df.set_index(["date", "city"]).index.isin(loc_pairs).astype(np.int8)

        is_hol = np.clip(is_nat + is_reg + is_loc, 0, 1).astype(np.int8)
        is_hol = np.where(is_work == 1, np.int8(0), is_hol)

        ctx["is_nat_holiday"] = is_nat
        ctx["is_local_or_reg_holiday"] = np.clip(is_reg + is_loc, 0, 1).astype(np.int8)
        ctx["is_effective_holiday"] = is_hol
        ctx["is_event_day"] = is_event
        ctx["is_work_day"] = is_work

        # Tách riêng 6 ngày lễ/sự kiện quốc gia có tác động doanh số mạnh nhất (từ top Darts/GBDT notebooks)
        nat_hol_rows = hol[(~hol["transferred"]) & (hol["locale"] == "National") & (hol["type"] != "Work Day")]
        nat_desc = nat_hol_rows["description"].astype(str).str.lower()
        specific_holidays = {
            "nat_navidad": nat_hol_rows[nat_desc.str.contains("navidad", na=False)]["date"],
            "nat_dia_la_madre": nat_hol_rows[nat_desc.str.contains("madre", na=False)]["date"],
            "nat_dia_trabajo": nat_hol_rows[nat_desc.str.contains("trabajo", na=False)]["date"],
            "nat_primer_dia_ano": nat_hol_rows[nat_desc.str.contains("primer dia del ano", na=False)]["date"],
            "nat_futbol": nat_hol_rows[nat_desc.str.contains("futbol", na=False)]["date"],
            "nat_dia_difuntos": nat_hol_rows[nat_desc.str.contains("difuntos", na=False)]["date"],
        }
        for hcol, hdates in specific_holidays.items():
            ctx[hcol] = np.asarray(d_level.isin(set(hdates)), dtype=np.int8)

        grp_hol = ctx.groupby(level="store_nbr", sort=False)["is_effective_holiday"]
        ctx["holiday_lead_1"] = grp_hol.shift(-1).fillna(0).astype(np.int8)
        ctx["holiday_lead_2"] = grp_hol.shift(-2).fillna(0).astype(np.int8)
        ctx["holiday_lag_1"] = grp_hol.shift(1).fillna(0).astype(np.int8)
        ctx["holiday_lag_7"] = grp_hol.shift(7).fillna(0).astype(np.int8)

    # 3. Giá dầu WTI vĩ mô Ecuador (oil.csv)
    oil_df = aux.get("oil")
    if oil_df is not None:
        oil = oil_df.copy()
        oil["date"] = pd.to_datetime(oil["date"])
        full_oil_dates = pd.date_range(min(oil["date"].min(), all_dates.min()), all_dates.max(), freq="D")
        oil_s = (
            oil.drop_duplicates("date")
            .set_index("date")["dcoilwtico"]
            .reindex(full_oil_dates)
            .interpolate(method="linear")
            .bfill()
            .ffill()
        )
        oil_feat = pd.DataFrame(index=full_oil_dates)
        oil_feat["oil_price"] = oil_s.astype(np.float32)
        oil_feat["oil_roll_mean_7"] = oil_s.rolling(7, min_periods=1).mean().astype(np.float32)
        oil_roll28 = oil_s.rolling(28, min_periods=1).mean()
        oil_feat["oil_roll_mean_28"] = oil_roll28.astype(np.float32)
        oil_feat["oil_change_7d"] = (oil_s - oil_s.shift(7)).fillna(0.0).astype(np.float32)
        oil_feat["oil_price_shock"] = ((oil_s / np.maximum(oil_roll28, 1.0)) - 1.0).astype(np.float32)

        oil_aligned = oil_feat.reindex(sd_idx.get_level_values("date"))
        oil_aligned.index = sd_idx
        for col in oil_aligned.columns:
            ctx[col] = oil_aligned[col]

    # 4. Lưu lượng giao dịch cửa hàng (transactions.csv — cắt nghiêm ngặt <= max_train_date)
    trans_df = aux.get("transactions")
    if trans_df is not None:
        tr_tx = trans_df.copy()
        tr_tx["date"] = pd.to_datetime(tr_tx["date"])
        tr_tx = tr_tx[tr_tx["date"] <= max_train_date]

        tx_min_date = min(tr_tx["date"].min(), all_dates.min() - pd.Timedelta(days=45))
        tx_all_dates = pd.date_range(tx_min_date, all_dates.max(), freq="D")
        tx_full_idx = pd.MultiIndex.from_product([stores_list, tx_all_dates], names=["store_nbr", "date"])

        tx_s = (
            tr_tx.drop_duplicates(["store_nbr", "date"])
            .set_index(["store_nbr", "date"])["transactions"]
            .reindex(tx_full_idx)
        )
        d_vals = tx_full_idx.get_level_values("date")
        tx_hist = np.where(d_vals <= max_train_date, np.log1p(np.clip(tx_s.fillna(0.0), 0.0, None)), np.nan)
        tx_series = pd.Series(tx_hist, index=tx_full_idx, dtype=np.float32)
        grp_tx = tx_series.groupby(level="store_nbr", sort=False)

        tx_feats = pd.DataFrame(index=tx_full_idx)
        tx_feats["store_tx_lag_16"] = grp_tx.shift(16).fillna(0.0).astype(np.float32)
        tx_feats["store_tx_lag_21"] = grp_tx.shift(21).fillna(0.0).astype(np.float32)
        tx_feats["store_tx_lag_28"] = grp_tx.shift(28).fillna(0.0).astype(np.float32)
        tx_feats["store_tx_dow_4w"] = (
            pd.concat([grp_tx.shift(21), grp_tx.shift(28), grp_tx.shift(35), grp_tx.shift(42)], axis=1)
            .mean(axis=1)
            .fillna(0.0)
            .astype(np.float32)
        )
        tx_shift16 = grp_tx.shift(16)
        tx_feats["store_tx_roll7_lag16"] = (
            tx_shift16.groupby(level="store_nbr", sort=False)
            .rolling(7, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .fillna(0.0)
            .astype(np.float32)
        )
        tx_feats["store_tx_roll28_lag16"] = (
            tx_shift16.groupby(level="store_nbr", sort=False)
            .rolling(28, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .fillna(0.0)
            .astype(np.float32)
        )
        tx_aligned = tx_feats.reindex(sd_idx).fillna(0.0)
        for col in tx_aligned.columns:
            ctx[col] = tx_aligned[col].astype(np.float32)

    return ctx


def _build_exogenous_features(
    full_grid: pd.DataFrame,
    store_categories: list[int],
    family_categories: list[str],
    store_date_ctx: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Tạo tập đặc trưng ngoại sinh (X) biết trước ở cả quá khứ và tương lai."""
    idx = full_grid.index
    dates = idx.get_level_values("date")
    stores = idx.get_level_values("store_nbr")
    families = idx.get_level_values("family")

    store_map = {s: i for i, s in enumerate(store_categories)}
    family_map = {f: i for i, f in enumerate(family_categories)}

    promo = full_grid["onpromotion"].astype(np.float32)
    log_promo = np.log1p(np.clip(promo, 0.0, None)).astype(np.float32)

    X = pd.DataFrame(index=idx)
    X["store_code"] = stores.map(store_map).astype(np.int16)
    X["family_code"] = families.map(family_map).astype(np.int16)
    X["onpromotion"] = promo
    if "promo_schedule_repaired" in full_grid.columns:
        X["promo_schedule_repaired"] = full_grid["promo_schedule_repaired"].astype(np.int8)
    X["log1p_onpromotion"] = log_promo
    X["has_promo"] = (promo > 0).astype(np.int8)

    grp_promo = X.groupby(level=["store_nbr", "family"], sort=False)["log1p_onpromotion"]
    X["promo_lag_1"] = grp_promo.shift(1).fillna(0.0).astype(np.float32)
    X["promo_lag_7"] = grp_promo.shift(7).fillna(0.0).astype(np.float32)
    X["promo_lead_1"] = grp_promo.shift(-1).fillna(0.0).astype(np.float32)
    X["promo_lead_3"] = grp_promo.shift(-3).fillna(0.0).astype(np.float32)
    X["promo_roll_mean_7"] = (
        grp_promo.transform(lambda s: s.rolling(7, min_periods=1).mean()).astype(np.float32)
    )
    X["promo_roll_mean_14"] = (
        grp_promo.transform(lambda s: s.rolling(14, min_periods=1).mean()).astype(np.float32)
    )
    X["promo_roll_mean_28"] = (
        grp_promo.transform(lambda s: s.rolling(28, min_periods=1).mean()).astype(np.float32)
    )
    X["promo_spike_vs_7d"] = (X["log1p_onpromotion"] - X["promo_roll_mean_7"]).astype(np.float32)
    X["promo_spike_vs_28d"] = (X["log1p_onpromotion"] - X["promo_roll_mean_28"]).astype(np.float32)

    X["store_promo_sum"] = (
        X.groupby(level=["store_nbr", "date"], sort=False)["log1p_onpromotion"]
        .transform("sum")
        .astype(np.float32)
    )
    X["family_promo_mean"] = (
        X.groupby(level=["family", "date"], sort=False)["log1p_onpromotion"]
        .transform("mean")
        .astype(np.float32)
    )
    X["promo_rel_vs_family"] = (X["log1p_onpromotion"] - X["family_promo_mean"]).astype(np.float32)
    X["store_active_promo_share"] = (
        X.groupby(level=["store_nbr", "date"], sort=False)["has_promo"]
        .transform("mean")
        .astype(np.float32)
    )
    X["family_active_promo_share"] = (
        X.groupby(level=["family", "date"], sort=False)["has_promo"]
        .transform("mean")
        .astype(np.float32)
    )

    # Ngữ cảnh rổ 14 ngành hàng chủ lực kéo lưu lượng khách toàn cửa hàng (từ rouaanaim 0.36999)
    staple_families = {
        "BEVERAGES",
        "BREAD/BAKERY",
        "CLEANING",
        "DAIRY",
        "DELI",
        "EGGS",
        "FROZEN FOODS",
        "GROCERY I",
        "HOME CARE",
        "MEATS",
        "PERSONAL CARE",
        "POULTRY",
        "PRODUCE",
        "LIQUOR,WINE,BEER",
    }
    is_staple = families.isin(staple_families)
    staple_lp = pd.Series(np.where(is_staple, log_promo.to_numpy(), np.nan), index=idx)
    store_staple = staple_lp.groupby(level=["store_nbr", "date"], sort=False).transform("mean").fillna(0.0)
    chain_staple = staple_lp.groupby(level="date", sort=False).transform("mean").fillna(0.0)
    X["store_staple_promo_mean"] = store_staple.astype(np.float32)
    X["store_staple_promo_rel"] = (store_staple - chain_staple).astype(np.float32)

    day = dates.day
    month = dates.month
    dow = dates.dayofweek
    doy = dates.dayofyear
    month_len = dates.days_in_month

    X["is_jan1"] = full_grid["is_jan1"].astype(np.int8)
    X["is_jan2"] = full_grid["is_jan2"].astype(np.int8)
    X["is_dec25"] = ((month == 12) & (day == 25)).astype(np.int8)
    X["is_dec24"] = ((month == 12) & (day == 24)).astype(np.int8)
    X["is_payday"] = ((day == 15) | dates.is_month_end).astype(np.int8)
    X["is_payday_window"] = (
        day.isin([14, 15, 16, 1]) | dates.is_month_end | (dates + pd.Timedelta(days=1)).is_month_end
    ).astype(np.int8)
    X["days_to_payday"] = np.minimum.reduce(
        [np.abs(day.to_numpy() - 15), day.to_numpy(), (month_len - day).to_numpy()]
    ).astype(np.float32)

    wage_phase = np.where(
        day.to_numpy() < 16,
        (day.to_numpy() - 1.0) / 15.0,
        (day.to_numpy() - 16.0) / np.maximum(month_len.to_numpy() - 15.0, 1.0),
    )
    X["wage_sin"] = np.sin(2.0 * np.pi * wage_phase).astype(np.float32)
    X["wage_cos"] = np.cos(2.0 * np.pi * wage_phase).astype(np.float32)
    X["wage_sin2"] = np.sin(4.0 * np.pi * wage_phase).astype(np.float32)
    X["wage_cos2"] = np.cos(4.0 * np.pi * wage_phase).astype(np.float32)

    X["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
    X["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)
    X["dom_sin"] = np.sin(2.0 * np.pi * day / 31.0).astype(np.float32)
    X["dom_cos"] = np.cos(2.0 * np.pi * day / 31.0).astype(np.float32)
    X["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
    X["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)
    X["doy_sin2"] = np.sin(4.0 * np.pi * doy / 365.25).astype(np.float32)
    X["doy_cos2"] = np.cos(4.0 * np.pi * doy / 365.25).astype(np.float32)

    if store_date_ctx is not None and len(store_date_ctx.columns) > 0:
        sd_lookup = pd.MultiIndex.from_arrays([stores, dates], names=["store_nbr", "date"])
        ctx_aligned = store_date_ctx.reindex(sd_lookup)
        ctx_aligned.index = idx
        X = pd.concat([X, ctx_aligned], axis=1)

        if "cluster_code" in X.columns:
            X["cluster_family_promo_mean"] = (
                X.groupby(["cluster_code", "family_code", dates], sort=False)["log1p_onpromotion"]
                .transform("mean")
                .astype(np.float32)
            )
        # Cờ tương tác mùa tựu trường vùng Sierra (10/08 - 10/09 cho SCHOOL AND OFFICE SUPPLIES)
        if "is_sierra" in X.columns:
            is_school_fam = (families == "SCHOOL AND OFFICE SUPPLIES").astype(np.int8)
            in_bts_window = (((month == 8) & (day >= 10)) | ((month == 9) & (day <= 10))).astype(np.int8)
            X["is_sierra_back_to_school"] = (
                X["is_sierra"].to_numpy() * is_school_fam * in_bts_window
            ).astype(np.int8)

    return X


def _repair_anomalous_future_promo_schedule(
    full_grid: pd.DataFrame,
    stores: list[int],
    families: list[str],
    all_dates: pd.DatetimeIndex,
    max_train_date: pd.Timestamp,
) -> pd.DataFrame:
    """Repair unusually concentrated promotion spikes in known future schedules.

    This follows a technique from a high-scoring Kaggle notebook: compare each
    future day's total and cross-store spread with the previous eight matching
    weekdays, then replace an anomalous schedule with the median nearby weekday
    schedule. Historical promotion values are never changed.
    """
    result = full_grid.copy()
    n_dates = len(all_dates)
    values = result["onpromotion"].to_numpy(dtype=np.float32).reshape(
        len(stores), len(families), n_dates
    ).transpose(2, 0, 1)
    original_values = values.copy()
    repaired = np.zeros((n_dates, len(stores)), dtype=np.int8)
    cutoff = int(all_dates.searchsorted(max_train_date, side="right") - 1)

    for day in range(max(cutoff + 1, 56), n_dates):
        reference = original_values[day - 7 * np.arange(1, 9)]
        typical_size = float(np.median(reference.sum(axis=(1, 2))))
        typical_spread = float(np.median(np.log1p(reference).std(axis=1).mean(axis=1)))
        observed = original_values[day]
        observed_spread = float(np.log1p(observed).std(axis=0).mean())
        neighbor_days = [
            day + offset for offset in (-14, -7, 7, 14) if 0 <= day + offset < n_dates
        ]
        if (
            typical_size > 0
            and observed.sum() > 1.45 * typical_size
            and observed_spread < 0.65 * typical_spread
        ):
            if neighbor_days:
                values[day] = np.median(original_values[neighbor_days], axis=0)
                repaired[day, :] = 1
            continue

        # Isolated single-store missing promo schedule surrounded by active days
        if 1 <= day < n_dates - 1 and neighbor_days:
            active = original_values[day - 1 : day + 2].sum(axis=2) > 0
            if int((~active[1]).sum()) <= 4:
                blank_stores = np.flatnonzero(active[0] & (~active[1]) & active[2])
                if len(blank_stores) > 0:
                    med_sched = np.median(original_values[neighbor_days], axis=0)
                    values[day, blank_stores, :] = med_sched[blank_stores, :]
                    repaired[day, blank_stores] = 1

    result["onpromotion"] = values.transpose(1, 2, 0).reshape(-1)
    result["promo_schedule_repaired"] = np.repeat(repaired.T, len(families), axis=0).reshape(-1)
    return result


def build_sktime_panel(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame | None = None,
    start_date: str | None = "2015-06-01",
    drop_closed_and_preopen_zeros: bool = True,
    earthquake_window: tuple[str, str] | None = (EARTHQUAKE_START, EARTHQUAKE_END),
    data_dir: str | Path = "data",
    include_2014_yoy_warmup: bool = True,
) -> dict[str, object]:
    """Chuẩn hóa dữ liệu sang định dạng `pd_multiindex_hier` của sktime (v4).

    Khi có `train.csv`, tự động nạp thêm dữ liệu mồi `05/2014 – 05/2015` (đặt `_valid_train_row = 0`
    để không tăng thời gian fit) nhằm điền đầy đủ 100% đặc trưng cùng kỳ năm trước (`YoY`) cho giai đoạn `2015–2017`.
    """
    tr = train_df.copy()
    tr["date"] = pd.to_datetime(tr["date"])
    fit_min_date = pd.to_datetime(start_date) if start_date is not None else tr["date"].min()
    if start_date is not None:
        tr = tr[tr["date"] >= fit_min_date].copy()

    if include_2014_yoy_warmup and fit_min_date == pd.Timestamp("2015-06-01"):
        warmup_df = _load_warmup_history_2014(data_dir, warmup_start="2014-05-01", before_date=fit_min_date)
        if warmup_df is not None and len(warmup_df) > 0:
            tr = pd.concat(
                [warmup_df[["date", "store_nbr", "family", "sales", "onpromotion"]], tr],
                ignore_index=True,
            )

    if future_df is not None:
        fu = future_df.copy()
        fu["date"] = pd.to_datetime(fu["date"])
        stores = sorted(set(tr["store_nbr"].unique()).union(fu["store_nbr"].unique()))
        families = sorted(set(tr["family"].unique()).union(fu["family"].unique()))
        min_date = tr["date"].min()
        max_train_date = tr["date"].max()
        max_future_date = fu["date"].max()
        all_dates = pd.date_range(min_date, max_future_date, freq="D")
    else:
        fu = None
        stores = sorted(tr["store_nbr"].unique())
        families = sorted(tr["family"].unique())
        min_date = tr["date"].min()
        max_train_date = tr["date"].max()
        all_dates = pd.date_range(min_date, max_train_date, freq="D")

    full_index = pd.MultiIndex.from_product(
        [stores, families, all_dates],
        names=["store_nbr", "family", "date"],
    )

    cols = ["onpromotion"]
    if fu is not None:
        combined_x = pd.concat(
            [
                tr[["store_nbr", "family", "date"] + cols],
                fu[["store_nbr", "family", "date"] + cols],
            ],
            ignore_index=True,
        )
    else:
        combined_x = tr[["store_nbr", "family", "date"] + cols]

    combined_x = (
        combined_x.drop_duplicates(subset=["store_nbr", "family", "date"], keep="last")
        .set_index(["store_nbr", "family", "date"])
        .reindex(full_index)
    )
    dates_idx = full_index.get_level_values("date")
    combined_x["onpromotion"] = combined_x["onpromotion"].fillna(0)
    combined_x = _repair_anomalous_future_promo_schedule(
        combined_x,
        stores,
        families,
        all_dates,
        max_train_date,
    )
    combined_x["is_jan1"] = ((dates_idx.month == 1) & (dates_idx.day == 1)).astype(np.int8)
    combined_x["is_jan2"] = ((dates_idx.month == 1) & (dates_idx.day == 2)).astype(np.int8)

    aux = load_auxiliary_tables(data_dir)
    store_date_ctx = _build_store_date_context(stores, all_dates, max_train_date, aux)
    X_all = _build_exogenous_features(combined_x, stores, families, store_date_ctx=store_date_ctx)

    train_dates_mask = full_index.get_level_values("date") <= max_train_date
    train_index = full_index[train_dates_mask]

    tr_indexed = tr.drop_duplicates(subset=["store_nbr", "family", "date"], keep="last").set_index(
        ["store_nbr", "family", "date"]
    )
    y_raw = tr_indexed[["sales"]].reindex(train_index)

    pos_tr = tr[tr["sales"] > 0]
    first_sale_map = pos_tr.groupby(["store_nbr", "family"])["date"].min()
    pair_idx_tr = pd.MultiIndex.from_arrays(
        [train_index.get_level_values("store_nbr"), train_index.get_level_values("family")],
        names=["store_nbr", "family"],
    )
    first_sale_aligned = first_sale_map.reindex(pair_idx_tr).to_numpy()
    tr_dates_arr = train_index.get_level_values("date").to_numpy()
    is_after_launch = (~pd.isna(first_sale_aligned)) & (tr_dates_arr >= first_sale_aligned)

    y_filled = y_raw["sales"].fillna(0.0)
    store_daily_sum = y_filled.groupby(level=["store_nbr", "date"], sort=False).transform("sum").to_numpy()
    is_store_open = store_daily_sum > 0.0

    # Chỉ lấy mẫu học từ fit_min_date trở đi (phần 2014 chỉ dùng làm lịch sử tính lag YoY)
    tr_dates_idx = train_index.get_level_values("date")
    valid_mask = np.asarray(tr_dates_idx >= fit_min_date, dtype=bool)

    if drop_closed_and_preopen_zeros:
        valid_mask &= is_after_launch & is_store_open

        closed_after_launch = is_after_launch & (~is_store_open)
        if np.any(closed_after_launch):
            y_clean = y_filled.copy()
            y_clean.loc[closed_after_launch] = np.nan
            grp_clean = y_clean.groupby(level=["store_nbr", "family"], sort=False)
            y_clean = y_clean.fillna(grp_clean.shift(7)).fillna(grp_clean.ffill()).fillna(0.0)
            y_filled = y_clean

    if earthquake_window is not None:
        eq_start, eq_end = pd.to_datetime(earthquake_window[0]), pd.to_datetime(earthquake_window[1])
        not_earthquake = ~((tr_dates_idx >= eq_start) & (tr_dates_idx <= eq_end))
        valid_mask &= np.asarray(not_earthquake, dtype=bool)

    y_tr_series = pd.DataFrame({"sales": y_filled.astype(np.float32)}, index=train_index)
    X_train = X_all.loc[train_index].copy()
    X_train[VALID_ROW_COL] = valid_mask.astype(np.int8)

    result: dict[str, object] = {
        "y_train": y_tr_series,
        "X_train": X_train,
        "y_future": None,
        "X_future": None,
        "fh": None,
        "future_meta": None,
    }

    if fu is not None:
        future_index = full_index[~train_dates_mask]
        n_horizon = len(pd.date_range(max_train_date + pd.Timedelta(days=1), fu["date"].max(), freq="D"))
        X_future = X_all.loc[future_index].copy()
        X_future[VALID_ROW_COL] = np.int8(1)
        result["X_future"] = X_future
        result["fh"] = ForecastingHorizon(np.arange(1, n_horizon + 1), is_relative=True)
        result["future_meta"] = fu[["id", "date", "store_nbr", "family"]].copy()
        if "sales" in fu.columns:
            result["y_future"] = (
                fu.set_index(["store_nbr", "family", "date"])[["sales"]]
                .reindex(future_index)
                .fillna(0.0)
                .astype(np.float32)
            )

    return result


class PanelLog1pTransformer(BaseTransformer):
    """Transformer chuẩn sktime áp dụng `log1p` / `expm1` vector hóa trên toàn bộ Panel/Hierarchy."""

    _tags = {
        "scitype:transform-input": "Series",
        "scitype:transform-output": "Series",
        "scitype:instancewise": True,
        "X_inner_mtype": ["pd.DataFrame", "pd-multiindex", "pd_multiindex_hier"],
        "y_inner_mtype": "None",
        "fit_is_empty": True,
        "transform-returns-same-time-index": True,
        "capability:inverse_transform": True,
        "skip-inverse-transform": False,
        "capability:multivariate": True,
    }

    def _transform(self, X, y=None):
        return pd.DataFrame(
            np.log1p(np.clip(X.to_numpy(dtype=np.float64), 0.0, None)),
            index=X.index,
            columns=X.columns,
        )

    def _inverse_transform(self, X, y=None):
        return pd.DataFrame(
            np.clip(np.expm1(X.to_numpy(dtype=np.float64)), 0.0, None),
            index=X.index,
            columns=X.columns,
        )


class PanelLog1pScaledTransformer(BaseTransformer):
    """Transformer chuẩn sktime áp dụng `log1p` rồi chuẩn hóa MinMax `[0, 1]` theo từng chuỗi `(store, family)`."""

    _tags = {
        "scitype:transform-input": "Series",
        "scitype:transform-output": "Series",
        "scitype:instancewise": False,
        "X_inner_mtype": ["pd.DataFrame", "pd-multiindex", "pd_multiindex_hier"],
        "y_inner_mtype": "None",
        "fit_is_empty": False,
        "transform-returns-same-time-index": True,
        "capability:inverse_transform": True,
        "skip-inverse-transform": False,
        "capability:multivariate": True,
    }

    def _fit(self, X, y=None):
        col = X.columns[0]
        z = pd.Series(np.log1p(np.clip(X[col].to_numpy(dtype=np.float64), 0.0, None)), index=X.index)
        if isinstance(X.index, pd.MultiIndex) and X.index.nlevels >= 2:
            grp_levels = list(range(X.index.nlevels - 1))
            g = z.groupby(level=grp_levels, sort=False)
            self._z_min_ = g.min()
            z_max = g.max()
            span = z_max - self._z_min_
            self._z_scale_ = span.where(span > 1e-6, 1.0)
            self._is_multi_ = True
        else:
            z_min = float(z.min())
            span = float(z.max() - z_min)
            self._z_min_ = z_min
            self._z_scale_ = span if span > 1e-6 else 1.0
            self._is_multi_ = False
        return self

    def _align_stats(self, idx: pd.Index) -> tuple[np.ndarray, np.ndarray]:
        if self._is_multi_ and isinstance(idx, pd.MultiIndex):
            key_idx = idx.droplevel(-1)
            z_min = self._z_min_.reindex(key_idx).fillna(0.0).to_numpy(dtype=np.float64)
            z_scale = self._z_scale_.reindex(key_idx).fillna(1.0).to_numpy(dtype=np.float64)
            return z_min, z_scale
        return np.full(len(idx), float(self._z_min_), dtype=np.float64), np.full(
            len(idx), float(self._z_scale_), dtype=np.float64
        )

    def _transform(self, X, y=None):
        col = X.columns[0]
        z = np.log1p(np.clip(X[col].to_numpy(dtype=np.float64), 0.0, None))
        z_min, z_scale = self._align_stats(X.index)
        scaled = (z - z_min) / z_scale
        return pd.DataFrame({col: scaled}, index=X.index)

    def _inverse_transform(self, X, y=None):
        col = X.columns[0]
        scaled = X[col].to_numpy(dtype=np.float64)
        z_min, z_scale = self._align_stats(X.index)
        z = np.clip(scaled * z_scale + z_min, 0.0, 20.0)
        return pd.DataFrame({col: np.clip(np.expm1(z), 0.0, None)}, index=X.index)


def compute_promo_lift_stats(
    y_vals: np.ndarray,
    has_promo: np.ndarray,
    valid_mask: np.ndarray,
    n_series: int,
    n_dates: int,
    prior_strength: float = 10.0,
) -> np.ndarray:
    """Tính độ nâng doanh số khi có khuyến mãi (`series_promo_lift`) có điều chuẩn Bayes cho từng chuỗi."""
    Y_m = np.where(valid_mask, y_vals, np.nan).reshape(n_series, n_dates)
    P_m = (has_promo.reshape(n_series, n_dates) > 0) & valid_mask.reshape(n_series, n_dates)
    NP_m = (~(has_promo.reshape(n_series, n_dates) > 0)) & valid_mask.reshape(n_series, n_dates)

    cnt_p = P_m.sum(axis=1).astype(np.float32)
    cnt_np = NP_m.sum(axis=1).astype(np.float32)

    sum_p = np.where(P_m, Y_m, 0.0).sum(axis=1).astype(np.float32)
    sum_np = np.where(NP_m, Y_m, 0.0).sum(axis=1).astype(np.float32)

    mean_np = np.where(cnt_np > 0, sum_np / np.maximum(cnt_np, 1.0), 0.0)
    mean_p = np.where(cnt_p > 0, sum_p / np.maximum(cnt_p, 1.0), mean_np)

    raw_lift = mean_p - mean_np
    weight = cnt_p / (cnt_p + prior_strength)
    return (raw_lift * weight).astype(np.float32)


class PanelLagWindowTransformer(BaseTransformer):
    """Transformer chuẩn sktime (v4): trễ đa tầng, YoY Back-to-School Delta, Promo Lift & phân cấp."""

    _tags = {
        "scitype:transform-input": "Series",
        "scitype:transform-output": "Series",
        "scitype:instancewise": False,
        "X_inner_mtype": ["pd.DataFrame", "pd-multiindex", "pd_multiindex_hier"],
        "y_inner_mtype": ["pd.DataFrame", "pd-multiindex", "pd_multiindex_hier"],
        "fit_is_empty": False,
        "requires_X": True,
        "requires_y": True,
        "transform-returns-same-time-index": True,
        "capability:inverse_transform": False,
        "skip-inverse-transform": True,
        "capability:multivariate": True,
    }

    def __init__(
        self,
        min_lag: int = 16,
        lags: tuple[int, ...] | None = None,
        windows: tuple[int, ...] = (7, 14, 28, 56),
    ):
        self.min_lag = min_lag
        self.lags = lags
        self.windows = windows
        super().__init__()

    def _effective_lags(self, has_lag728: bool = False) -> tuple[int, ...]:
        if self.lags is not None:
            return self.lags
        ml = self.min_lag
        base_set = {
            ml,
            ml + 1,
            ml + 2,
            ml + 3,
            7,
            14,
            21,
            28,
            35,
            42,
            56,
            364,
        }
        if has_lag728:
            base_set.add(728)
        base = sorted(base_set)
        return tuple(l for l in base if l >= ml)

    def _fit(self, X, y=None):
        target_col = y.columns[0]
        self._target_col_ = target_col
        y_sorted = y[[target_col]].sort_index()
        X_sorted = X.reindex(y_sorted.index)
        self._y_history_ = y_sorted

        pairs = y_sorted.index.droplevel(-1).unique()
        dates = y_sorted.index.get_level_values(-1).unique().sort_values()
        n_series = len(pairs)
        n_dates = len(dates)
        self._pairs_ = pairs
        self._hist_dates_ = dates

        stores_arr = pairs.get_level_values(0).to_numpy()
        fams_arr = pairs.get_level_values(1).to_numpy()
        _, store_inv, _ = np.unique(stores_arr, return_inverse=True, return_counts=True)
        _, family_inv, _ = np.unique(fams_arr, return_inverse=True, return_counts=True)
        self._store_inv_ = store_inv
        self._n_stores_ = int(store_inv.max()) + 1
        self._family_inv_ = family_inv
        self._n_families_ = int(family_inv.max()) + 1

        Y_mat = y_sorted[target_col].to_numpy(dtype=np.float32).reshape(n_series, n_dates)
        self._Y_hist_mat_ = Y_mat

        if VALID_ROW_COL in X_sorted.columns:
            v_flat = X_sorted[VALID_ROW_COL].to_numpy(dtype=np.int8) == 1
            V_mat = v_flat.reshape(n_series, n_dates)
        else:
            v_flat = np.ones(len(y_sorted), dtype=bool)
            V_mat = np.ones((n_series, n_dates), dtype=bool)

        Y_masked = np.where(V_mat, Y_mat, np.nan)
        valid_counts = V_mat.sum(axis=1)
        has_valid = valid_counts > 0

        s_mean = np.zeros(n_series, dtype=np.float32)
        s_std = np.zeros(n_series, dtype=np.float32)
        s_max = np.zeros(n_series, dtype=np.float32)
        s_all_max = Y_mat.max(axis=1).astype(np.float32)
        s_zrate = np.ones(n_series, dtype=np.float32)

        if np.any(has_valid):
            s_mean[has_valid] = np.nanmean(Y_masked[has_valid], axis=1).astype(np.float32)
            s_std[has_valid] = np.nanstd(Y_masked[has_valid], axis=1).astype(np.float32)
            s_max = Y_mat[:, -min(n_dates, 400) :].max(axis=1).astype(np.float32)
            zero_hits = ((Y_mat <= 1e-6) & V_mat).sum(axis=1)
            s_zrate[has_valid] = (zero_hits[has_valid] / valid_counts[has_valid]).astype(np.float32)

        self._s_mean_ = s_mean
        self._s_std_ = s_std
        self._s_max_ = s_max
        self._s_all_max_ = s_all_max
        self._s_zrate_ = s_zrate
        self._has_lag728_ = bool(n_dates > 1100)

        if "has_promo" in X_sorted.columns:
            self._s_promo_lift_ = compute_promo_lift_stats(
                Y_mat.reshape(-1),
                X_sorted["has_promo"].to_numpy(dtype=np.int8),
                v_flat,
                n_series=n_series,
                n_dates=n_dates,
            )
        else:
            self._s_promo_lift_ = np.zeros(n_series, dtype=np.float32)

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
        return self

    def _transform(self, X, y=None):
        X_sorted = X.sort_index()
        x_dates = X_sorted.index.get_level_values(-1).unique().sort_values()
        min_all_dt = min(self._hist_dates_.min(), x_dates.min())
        max_all_dt = max(self._hist_dates_.max(), x_dates.max())
        all_dates = pd.date_range(min_all_dt, max_all_dt, freq="D")
        n_series = len(self._pairs_)
        n_all = len(all_dates)

        # Khởi tạo ma trận 2D (n_series, n_all) siêu nhanh
        if n_all == len(self._hist_dates_) and all_dates.equals(self._hist_dates_):
            Y_all = self._Y_hist_mat_
        else:
            Y_all = np.full((n_series, n_all), np.nan, dtype=np.float32)
            hist_pos = np.searchsorted(all_dates, self._hist_dates_)
            Y_all[:, hist_pos] = self._Y_hist_mat_

        target_t = np.searchsorted(all_dates, x_dates)
        n_t = len(target_t)
        eff_lags = self._effective_lags(has_lag728=getattr(self, "_has_lag728_", False))

        cols_2d: dict[str, np.ndarray] = {}
        for lag in eff_lags:
            arr = np.full((n_series, n_t), np.nan, dtype=np.float32)
            ok = target_t >= lag
            if np.any(ok):
                arr[:, ok] = Y_all[:, target_t[ok] - lag]
            cols_2d[f"y_lag_{lag}"] = arr

        first_dow_lag = ((self.min_lag + 6) // 7) * 7
        dow_lags_8 = [first_dow_lag + 7 * k for k in range(8)]
        dow_stack = np.full((8, n_series, n_t), np.nan, dtype=np.float32)
        for idx_k, l_val in enumerate(dow_lags_8):
            ok = target_t >= l_val
            if np.any(ok):
                dow_stack[idx_k][:, ok] = Y_all[:, target_t[ok] - l_val]

        dow_4 = dow_stack[:4]
        cols_2d["y_same_dow_mean_4w"] = np.nanmean(dow_4, axis=0).astype(np.float32)
        cols_2d["y_same_dow_mean_8w"] = np.nanmean(dow_stack, axis=0).astype(np.float32)
        cols_2d["y_same_dow_median_4w"] = np.nanmedian(dow_4, axis=0).astype(np.float32)
        cols_2d["y_same_dow_min_4w"] = np.nanmin(dow_4, axis=0).astype(np.float32)
        cols_2d["y_same_dow_max_4w"] = np.nanmax(dow_4, axis=0).astype(np.float32)

        ml = self.min_lag
        for w in self.windows:
            rmean = np.full((n_series, n_t), np.nan, dtype=np.float32)
            rstd = np.zeros((n_series, n_t), dtype=np.float32)
            min_req = ml + w - 1
            ok_full = target_t >= min_req
            if np.any(ok_full):
                sw = np.lib.stride_tricks.sliding_window_view(Y_all, w, axis=1)
                win_slice = sw[:, target_t[ok_full] - min_req]
                rmean[:, ok_full] = win_slice.mean(axis=-1)
                rstd[:, ok_full] = win_slice.std(axis=-1)
            # Xử lý các cột biên có ml <= t < ml + w - 1
            ok_part = (target_t >= ml) & (~ok_full)
            if np.any(ok_part):
                for idx_p in np.where(ok_part)[0]:
                    t_val = int(target_t[idx_p])
                    seg = Y_all[:, max(0, t_val - ml - w + 1) : t_val - ml + 1]
                    rmean[:, idx_p] = seg.mean(axis=1)
                    if seg.shape[1] >= 2:
                        rstd[:, idx_p] = seg.std(axis=1)
            cols_2d[f"y_roll_mean_{w}"] = rmean.astype(np.float32)
            cols_2d[f"y_roll_std_{w}"] = rstd.astype(np.float32)

        # YoY Back-to-School Delta: [t-367..t-361] vs [t-381..t-368]
        yoy_cur7 = np.full((n_series, n_t), np.nan, dtype=np.float32)
        yoy_delta = np.zeros((n_series, n_t), dtype=np.float32)
        if n_all >= 382:
            sw7_all = np.lib.stride_tricks.sliding_window_view(Y_all, 7, axis=1)
            sw14_all = np.lib.stride_tricks.sliding_window_view(Y_all, 14, axis=1)
            ok367 = target_t >= 367
            if np.any(ok367):
                yoy_cur7[:, ok367] = sw7_all[:, target_t[ok367] - 367].mean(axis=-1)
            ok381 = target_t >= 381
            if np.any(ok381):
                c7 = sw7_all[:, target_t[ok381] - 367].mean(axis=-1)
                p14 = sw14_all[:, target_t[ok381] - 381].mean(axis=-1)
                yoy_delta[:, ok381] = c7 - p14
        cols_2d["y_yoy_roll_7"] = yoy_cur7
        cols_2d["y_yoy_seasonal_delta"] = yoy_delta
        if 14 in self.windows:
            cols_2d["y_yoy_projected"] = (cols_2d["y_roll_mean_14"] + yoy_delta).astype(np.float32)

        if 7 in self.windows and 28 in self.windows:
            cols_2d["y_trend_7_vs_28"] = (cols_2d["y_roll_mean_7"] - cols_2d["y_roll_mean_28"]).astype(np.float32)

        if "y_roll_mean_7" in cols_2d:
            r7_mat = cols_2d["y_roll_mean_7"]
            st_m = np.zeros_like(r7_mat, dtype=np.float32)
            fa_m = np.zeros_like(r7_mat, dtype=np.float32)
            for s_i in range(self._n_stores_):
                m = self._store_inv_ == s_i
                st_m[m] = np.nanmean(r7_mat[m], axis=0)
            for f_i in range(self._n_families_):
                m = self._family_inv_ == f_i
                fa_m[m] = np.nanmean(r7_mat[m], axis=0)
            cols_2d["store_lag_roll7_mean"] = st_m
            cols_2d["family_lag_roll7_mean"] = fa_m

        flat_feats: dict[str, np.ndarray] = {k: v.reshape(-1) for k, v in cols_2d.items()}
        flat_feats["series_hist_mean"] = np.repeat(self._s_mean_, n_t)
        flat_feats["series_hist_std"] = np.repeat(self._s_std_, n_t)
        flat_feats["series_hist_max"] = np.repeat(self._s_max_, n_t)
        flat_feats["series_all_max"] = np.repeat(self._s_all_max_, n_t)
        flat_feats["series_zero_rate"] = np.repeat(self._s_zrate_, n_t)
        flat_feats["series_promo_lift"] = np.repeat(self._s_promo_lift_, n_t)

        x_dows = x_dates.dayofweek.to_numpy()
        dow_exp = self._dow_prof_mat_[:, x_dows].reshape(-1)
        flat_feats["series_dow_profile_180d"] = dow_exp
        flat_feats["series_dow_diff"] = (dow_exp - flat_feats["series_hist_mean"]).astype(np.float32)

        if "has_promo" in X_sorted.columns:
            flat_feats["promo_expected_y"] = (
                dow_exp + X_sorted["has_promo"].to_numpy(dtype=np.float32) * flat_feats["series_promo_lift"]
            ).astype(np.float32)

        feat_df = pd.DataFrame(flat_feats, index=X_sorted.index)
        out = pd.concat([X_sorted, feat_df], axis=1)
        return out if X.index.equals(X_sorted.index) else out.reindex(X.index)
