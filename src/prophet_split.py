"""
Prophet cho Store Sales tren DU LIEU DA CHIA cua ban (thu muc data/split):
    train_split.csv     01/06/2015 -> 14/07/2017   (huan luyen)
    validate_split.xlsx 15/07/2017 -> 30/07/2017   (16 ngay, kiem dinh)
    test_split.xlsx     31/07/2017 -> 15/08/2017   (16 ngay, test)
Moi chuoi (cua hang x nhom hang) mot mo hinh Prophet tren y = log1p(sales).

Cai dat:   pip install prophet pandas numpy joblib openpyxl
Chay:      python prophet_split.py validate   # fit tren train, du doan 15-30/7, in RMSLE
           python prophet_split.py test       # fit tren train+validate, du doan 31/7-15/8, in RMSLE
           python prophet_split.py final      # fit tren ca 3 phan (den 15/8), du doan 16-31/8 -> submission.csv cho Kaggle
           python prophet_split.py all        # chay ca ba
Dat DATA_DIR neu du lieu khong nam o duong dan mac dinh ben duoi (thu muc chua split/, holidays_events.csv, test.csv, sample_submission.csv).
"""
import os, sys, time, logging, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
warnings.filterwarnings('ignore')

DATA = os.environ.get('DATA_DIR', '/Users/nguyenminhnhat/Documents/store-sales-forecasting/data')
OUT = os.environ.get('OUT_DIR', os.path.join(DATA, 'prophet_output'))
os.makedirs(OUT, exist_ok=True)
H = 16                                                   # so ngay du bao
CUTS = {'validate': '2017-07-14', 'test': '2017-07-30', 'final': '2017-08-15'}   # ngay cuoi cung "da biet" cua tung che do


# ---------------------------------------------------------------- 1. doc du lieu da chia
def load_panel():
    tr = pd.read_csv(os.path.join(DATA, 'split', 'train_split.csv'), parse_dates=['date'])
    va = pd.read_excel(os.path.join(DATA, 'split', 'validate_split.xlsx')); te = pd.read_excel(os.path.join(DATA, 'split', 'test_split.xlsx'))
    va['date'] = pd.to_datetime(va['date']); te['date'] = pd.to_datetime(te['date'])
    kg = pd.read_csv(os.path.join(DATA, 'test.csv'), parse_dates=['date'])           # test that cua Kaggle (16-31/8/2017), khong co sales
    cols = ['date', 'store_nbr', 'family', 'sales', 'onpromotion']
    known = pd.concat([tr[cols], va[cols], te[cols]], ignore_index=True)
    series = pd.DataFrame([(s, f) for s in sorted(known.store_nbr.unique()) for f in sorted(known.family.unique())], columns=['store_nbr', 'family'])
    sidx = {(s, f): i for i, (s, f) in enumerate(zip(series.store_nbr, series.family))}
    dates = pd.date_range('2015-06-01', '2017-08-31'); di = {d: i for i, d in enumerate(dates)}
    n_d, n_s = len(dates), len(series)
    S = np.full((n_d, n_s), np.nan, dtype=np.float64); P = np.zeros((n_d, n_s), dtype=np.float64)
    for df, has in ((known, True), (kg, False)):
        r = df.date.map(di).values; c = np.array([sidx[(a, b)] for a, b in zip(df.store_nbr, df.family)])
        P[r, c] = df.onpromotion.values
        if has: S[r, c] = df.sales.values
    return dict(series=series, sidx=sidx, dates=dates, di=di, S=S, P=P, kg=kg)


def clean(S_raw, upto):
    """Lam sach CHI bang du lieu <= upto: NaN truoc ngay ban dau tien cua chuoi, NaN khi ca cua hang khong ban gi >= 30 ngay lien tiep."""
    S = S_raw[:upto + 1].copy(); n_d, n_s = S.shape
    pos = np.nan_to_num(S) > 0; first = np.where(pos.any(0), pos.argmax(0), n_d)
    for j in range(n_s): S[:first[j], j] = np.nan
    return S


def mask_closures(S, series):
    S = S.copy(); n_d = len(S)
    for s in series.store_nbr.unique():
        cols = np.where(series.store_nbr.values == s)[0]
        tot = np.nansum(S[:, cols], axis=1); obs = ~np.isnan(S[:, cols[0]]); z = (tot == 0) & obs
        if not (tot > 0).any(): continue
        z[:np.argmax(tot > 0)] = False; i = 0
        while i < n_d:
            if z[i]:
                k = i
                while k < n_d and z[k]: k += 1
                if k - i >= 30: S[i:k, cols] = np.nan
                i = k
            else: i += 1
    return S


def load_holidays():
    ho = pd.read_csv(os.path.join(DATA, 'holidays_events.csv'), parse_dates=['date'])
    ho = ho[ho.type.isin(['Holiday', 'Additional', 'Bridge', 'Transfer']) & (~ho.transferred) & (ho.locale == 'National')]
    hol = ho[['date', 'description']].rename(columns={'date': 'ds', 'description': 'holiday'}).drop_duplicates().reset_index(drop=True)
    hol['lower_window'] = 0; hol['upper_window'] = 0
    return hol


# ---------------------------------------------------------------- 2. mot mo hinh Prophet cho mot chuoi
def fit_one(ds, y, promo, ds_f, promo_f, hol):
    """Tra ve log1p(sales) du doan cho cac ngay ds_f.
    Cau hinh chon bang kiem dinh: bo mua vu nam, mua vu tuan, ngay le quoc gia, khuyen mai, co ngay luong (dau/giua/cuoi thang),
    hieu chinh theo muc 28 ngay cuoi, chuoi ngan (< 200 ngay) bo xu huong, du doan bi kep trong khoang da quan sat 120 ngay cuoi."""
    import numpy as np, pandas as pd, logging
    from prophet import Prophet
    logging.getLogger('cmdstanpy').disabled = True; logging.getLogger('prophet').disabled = True
    df = pd.DataFrame({'ds': ds, 'y': y}); fut = pd.DataFrame({'ds': ds_f}); short = len(df) < 200
    m = Prophet(growth='flat' if short else 'linear', weekly_seasonality=True, yearly_seasonality=False, daily_seasonality=False,
                holidays=hol, changepoint_prior_scale=0.05, n_changepoints=0 if short else 15, uncertainty_samples=0)
    regs = []
    if promo.max() > 0:
        df['promo'] = promo; fut['promo'] = promo_f; m.add_regressor('promo'); regs.append('promo')
    for nm, f in (('p_start', lambda t: t.dt.day <= 3), ('p_mid', lambda t: (t.dt.day >= 14) & (t.dt.day <= 16)),
                  ('p_end', lambda t: (t.dt.days_in_month - t.dt.day) <= 1)):
        df[nm] = f(df.ds).astype(float); fut[nm] = f(fut.ds).astype(float); m.add_regressor(nm); regs.append(nm)
    m.fit(df)
    yh = m.predict(fut)['yhat'].values
    ins = m.predict(df.tail(28)[['ds'] + regs])['yhat'].values
    yh = yh + float(np.mean(df.y.values[-28:] - ins))                      # hieu chinh theo muc gan nhat
    lo, hi = np.min(y[-120:]), np.max(y[-120:])
    return np.clip(yh, max(lo, 0), hi)


# ---------------------------------------------------------------- 3. du bao 16 ngay sau ngay cat
def forecast(W, c0, hol):
    """c0 = chi so ngay cuoi cung da biet. Chi dung sales/khuyen mai cua cac ngay <= c0 (+ khuyen mai cua 16 ngay du bao, biet truoc)."""
    S = mask_closures(clean(W['S'], c0), W['series']); L = np.log1p(S); n_s = L.shape[1]
    ds_f = W['dates'][c0 + 1:c0 + 1 + H]; out = np.zeros((H, n_s)); jobs, idx = [], []
    for j in range(n_s):
        y = L[:, j]; ok = ~np.isnan(y)
        if np.nansum(W['S'][c0 - 14:c0 + 1, j]) == 0: continue               # khong ban gi 15 ngay cuoi -> du doan 0
        if ok.sum() < 60:                                                     # chuoi qua moi: dung TB 28 ngay
            out[:, j] = np.nan_to_num(np.nanmean(L[c0 - 27:c0 + 1, j])); continue
        jobs.append(delayed(fit_one)(W['dates'][:c0 + 1][ok], y[ok], np.log1p(W['P'][:c0 + 1, j])[ok], ds_f,
                                     np.log1p(W['P'][c0 + 1:c0 + 1 + H, j]), hol)); idx.append(j)
    for j, r in zip(idx, Parallel(n_jobs=-1)(jobs)): out[:, j] = r
    return out                                                                # (16, n_s) log1p(sales)


def rmsle(pred_log, W, c0):
    truth = np.log1p(W['S'][c0 + 1:c0 + 1 + H]); return float(np.sqrt(np.mean((pred_log - truth) ** 2)))


def save_split_pred(name, W, c0, pred_log, split_file):
    """Ghi du doan theo id cua file chia (de doi chieu): id, date, store_nbr, family, sales_that, sales_du_doan"""
    df = pd.read_excel(os.path.join(DATA, 'split', split_file)); df['date'] = pd.to_datetime(df['date'])
    r = df.date.map(W['di']).values - c0 - 1; s = np.array([W['sidx'][(a, f)] for a, f in zip(df.store_nbr, df.family)])
    df['sales_pred'] = np.maximum(np.expm1(pred_log[r, s]), 0)
    df[['id', 'date', 'store_nbr', 'family', 'sales', 'sales_pred']].to_csv(os.path.join(OUT, f'prophet_{name}_pred.csv'), index=False)


def run(mode, W, hol):
    c0 = W['di'][pd.Timestamp(CUTS[mode])]; t0 = time.time(); pred = forecast(W, c0, hol)
    print(f'[{mode}] xong {W["S"].shape[1]} chuoi trong {time.time() - t0:.0f}s (ngay cuoi da biet {CUTS[mode]})', flush=True)
    if mode == 'validate':
        print(f'[validate] RMSLE 15/7-30/7/2017 = {rmsle(pred, W, c0):.4f}'); save_split_pred('validate', W, c0, pred, 'validate_split.xlsx')
        base = np.tile(np.nan_to_num(np.nanmean(np.log1p(clean(W['S'], c0))[c0 - 27:c0 + 1], 0)), (H, 1))
        print(f'[validate] (tham chieu) baseline TB 28 ngay = {rmsle(base, W, c0):.4f}')
    elif mode == 'test':
        print(f'[test] RMSLE 31/7-15/8/2017 = {rmsle(pred, W, c0):.4f}'); save_split_pred('test', W, c0, pred, 'test_split.xlsx')
        base = np.tile(np.nan_to_num(np.nanmean(np.log1p(clean(W['S'], c0))[c0 - 27:c0 + 1], 0)), (H, 1))
        print(f'[test] (tham chieu) baseline TB 28 ngay = {rmsle(base, W, c0):.4f}')
    else:
        kg = W['kg']; r = kg.date.map(W['di']).values - c0 - 1; s = np.array([W['sidx'][(a, f)] for a, f in zip(kg.store_nbr, kg.family)])
        sub = pd.DataFrame({'id': kg.id.values, 'sales': np.maximum(np.expm1(pred[r, s]), 0)})
        ss = pd.read_csv(os.path.join(DATA, 'sample_submission.csv'))
        assert (sub.id.values == ss.id.values).all() and len(sub) == 28512 and not sub.sales.isna().any() and (sub.sales >= 0).all()
        sub.to_csv(os.path.join(OUT, 'submission.csv'), index=False); print('[final] da ghi', os.path.join(OUT, 'submission.csv'), sub.shape)


if __name__ == '__main__':
    modes = ['validate', 'test', 'final'] if (len(sys.argv) < 2 or sys.argv[1] == 'all') else [sys.argv[1]]
    W = load_panel(); hol = load_holidays(); print('doc xong du lieu: ', W['S'].shape, flush=True)
    for m in modes: run(m, W, hol)
