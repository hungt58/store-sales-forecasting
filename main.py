# =====================================================================
# Store Sales - GHEP 3 MO HINH: tuyen tinh (theo nhom hang + theo cua hang) 21% + LightGBM 67% + Prophet 12% (trong so chon bang kiem dinh)
# Chay tren may: python main.py (ca 3 che do) | python main.py validate|test|final.  Ket qua nam trong outputs/
# Add Input: cuoc thi Store Sales + dataset da chia cua nhom (3 file split)
# =====================================================================
# %% 0. cau hinh
import os, json, time, warnings, logging, glob
import numpy as np, pandas as pd, scipy.sparse as sp
warnings.filterwarnings('ignore')

# ---- CHE DO CHAY: chon 1 trong 3 -------------------------------------------------------------
#   'validate': hoc tren train_split  (den 14/7/2017) -> du doan 15-30/7 -> cham diem bang validate_split
#   'test'    : hoc tren train + validate (den 30/7)  -> du doan 31/7-15/8 -> cham diem bang test_split
#   'final'   : hoc tren ca 3 phan (den 15/8)         -> du doan 16-31/8 (test.csv cua Kaggle) -> ghi submission.csv de nop
import sys, subprocess
PROJECT = os.environ.get('PROJECT_DIR', '/Users/nguyenminhnhat/Documents/store-sales-forecasting/')   # thu muc goc cua bai tap (chua data/, outputs/)
MODE = sys.argv[1] if len(sys.argv) > 1 else 'all'     # python main.py            -> chay ca 3 che do lien tiep
assert MODE in ('validate', 'test', 'final', 'all')    # python main.py validate | test | final -> chay 1 che do

if MODE == 'all':                                      # bo dieu phoi: moi che do chay trong 1 tien trinh rieng (sach bo nho)
    for m in ('validate', 'test', 'final'):
        print('\n===== che do', m, '=====', flush=True)
        rc = subprocess.call([sys.executable, os.path.abspath(__file__), m])
        if rc != 0: sys.exit(rc)
    print('\n================ TOM TAT ================')
    for m in ('validate', 'test'):
        sc = json.load(open(PROJECT + 'outputs/' + m + '/scores.json'))
        print(m.ljust(9), sc['du_doan'], {k: v for k, v in sc['rmsle'].items()})
    print('final    ', PROJECT + 'outputs/submission/submission.csv', '<- nop file nay len Kaggle')
    sys.exit(0)

# ---- CHE DO CHAY -----------------------------------------------------------------------------
#   'validate': hoc tren train_split  (den 14/7/2017) -> du doan 15-30/7 -> cham diem bang validate_split
#   'test'    : hoc tren train + validate (den 30/7)  -> du doan 31/7-15/8 -> cham diem bang test_split
#   'final'   : hoc tren ca 3 phan (den 15/8)         -> du doan 16-31/8 (test.csv cua Kaggle) -> ghi submission.csv de nop
CUT = {'validate': '2017-07-14', 'test': '2017-07-30', 'final': '2017-08-15'}[MODE]     # ngay cuoi cung "da biet"

DATA = PROJECT + 'data/'                               # test.csv, stores.csv, holidays_events.csv, sample_submission.csv
SPLIT = DATA + 'split/'                                # train_split, validate_split, test_split
OUT_DIR = PROJECT + 'outputs/' + ('submission' if MODE == 'final' else MODE) + '/'
os.makedirs(OUT_DIR, exist_ok=True)
OUT = OUT_DIR + 'submission.csv'
LAM_FAM, LAM_STO = 1e-2, 1e-4

def read_split(name):
    f = glob.glob(SPLIT + name + '.*')[0]
    d = pd.read_csv(f) if f.endswith('.csv') else pd.read_excel(f)
    d['date'] = pd.to_datetime(d['date'])
    return d[['id', 'date', 'store_nbr', 'family', 'sales', 'onpromotion']]

full = pd.concat([read_split('train_split'), read_split('validate_split'), read_split('test_split')], ignore_index=True)
assert full.date.max() == pd.Timestamp('2017-08-15') and not full.duplicated(['date', 'store_nbr', 'family']).any()

tr = full[full.date <= CUT].reset_index(drop=True)                 # CHI nhung gi da biet den ngay CUT: mo hinh khong nhin thay tuong lai
if MODE == 'final':
    te = pd.read_csv(DATA + 'test.csv', parse_dates=['date'])      # 16-31/8/2017 cua Kaggle, khong co sales
    truth_df = None
else:
    truth_df = full[(full.date > CUT) & (full.date <= pd.Timestamp(CUT) + pd.Timedelta(days=16))].reset_index(drop=True)
    te = truth_df.drop(columns='sales')                            # 16 ngay can du doan (giu khuyen mai vi khuyen mai biet truoc)
st = pd.read_csv(DATA + 'stores.csv')
ho = pd.read_csv(DATA + 'holidays_events.csv', parse_dates=['date'])
ss = pd.read_csv(DATA + 'sample_submission.csv')
print('MODE =', MODE, '| hoc', tr.date.min().date(), '->', tr.date.max().date(), tr.shape, '| du doan', te.date.min().date(), '->', te.date.max().date(), te.shape)

# %% 1. ma tran ngay x chuoi, lam sach (NaN truoc ngay ban dau tien, NaN khi cua hang dong >= 30 ngay)
dates = pd.date_range('2013-01-01', '2017-08-31'); DI = {d: i for i, d in enumerate(dates)}
fams = sorted(tr.family.unique()); fam_code = {f: i for i, f in enumerate(fams)}
series = pd.DataFrame([(s, f) for s in sorted(tr.store_nbr.unique()) for f in fams], columns=['store_nbr', 'family'])
series['fam'] = series.family.map(fam_code)
sidx = {(s, f): i for i, (s, f) in enumerate(zip(series.store_nbr, series.family))}
n_d, n_s = len(dates), len(series)
S = np.full((n_d, n_s), np.nan, dtype=np.float32); P = np.zeros((n_d, n_s), dtype=np.float32)
for df, has_sales in ((tr, True), (te, False)):
    r = df.date.map(DI).values; c = np.array([sidx[(a, b)] for a, b in zip(df.store_nbr, df.family)])
    P[r, c] = df.onpromotion.values
    if has_sales: S[r, c] = df.sales.values
S_raw = S.copy()
S_pos = np.where(np.nan_to_num(S) > 0, 1, 0)
first = np.where(S_pos.any(0), S_pos.argmax(0), n_d)
for j in range(n_s): S[:first[j], j] = np.nan
for s in series.store_nbr.unique():
    cols = np.where(series.store_nbr.values == s)[0]
    tot = np.nansum(S_raw[:, cols], axis=1); obs = ~np.isnan(S_raw[:, cols[0]])
    z = (tot == 0) & obs; z[:np.argmax(tot > 0)] = False
    i = 0
    while i < n_d:
        if z[i]:
            k = i
            while k < n_d and z[k]: k += 1
            if k - i >= 30: S[i:k, cols] = np.nan
            i = k
        else: i += 1
L = np.log1p(S).astype(np.float32)
Zm = np.where(np.isnan(S), np.nan, (S == 0).astype(np.float32)).astype(np.float32)
dow = dates.dayofweek.values; dom = dates.day.values; dme = dates.days_in_month.values - dom
# ngay le quoc gia / vung / dia phuong
ho['real'] = ho.type.isin(['Holiday', 'Additional', 'Bridge', 'Transfer']) & (~ho.transferred); ho['event'] = (ho.type == 'Event')
store_state = st.set_index('store_nbr').state; store_city = st.set_index('store_nbr').city
stores_sorted = sorted(series.store_nbr.unique()); sx = {s: i for i, s in enumerate(stores_sorted)}
H_nat = np.zeros(n_d, np.float32); H_ev = np.zeros(n_d, np.float32)
H_reg = np.zeros((n_d, len(stores_sorted)), np.float32); H_loc = np.zeros((n_d, len(stores_sorted)), np.float32)
for _, r in ho.iterrows():
    if r.date not in DI: continue
    i = DI[r.date]
    if r.event and r.locale == 'National': H_ev[i] = 1
    if not r.real: continue
    if r.locale == 'National': H_nat[i] = 1
    elif r.locale == 'Regional':
        for s in stores_sorted:
            if store_state[s] == r.locale_name: H_reg[i, sx[s]] = 1
    elif r.locale == 'Local':
        for s in stores_sorted:
            if store_city[s] == r.locale_name: H_loc[i, sx[s]] = 1
store = series.store_nbr.values; fam = series.fam.values; store_ix = np.array([sx[s] for s in store])
S_ = np.nan_to_num(np.where(np.isnan(L), np.nan, np.expm1(L)))
print('prep xong', S.shape, flush=True)

# %% 2. dac diem theo ngay cat (chi dung ngay <= ngay cat)
COLS = ['store_nbr', 'family', 'dow', 'm7', 'm14', 'm28', 'm56', 'sd28', 'cnt28', 'zsh28', 'dsnz', 'd1', 'd4', 'd8',
        'd4_m28', 'm7_m28', 'm56_m28', 'h', 'dom', 'dme', 'logp', 'pm28', 'prel', 'nat_hol', 'reg_hol', 'loc_hol', 'ev',
        'hol_prev', 'hol_next']
cix = {n: i for i, n in enumerate(COLS)}
def cutoff_block(ic):
    m = {n: np.nanmean(L[ic - n + 1:ic + 1], 0) for n in (7, 14, 28, 56)}
    w28 = L[ic - 27:ic + 1]; sd28 = np.nanstd(w28, axis=0); cnt28 = (~np.isnan(w28)).sum(0).astype(np.float32)
    zsh = np.nanmean(Zm[ic - 27:ic + 1], 0)
    nz = (np.nan_to_num(S_[ic - 119:ic + 1]) > 0)[::-1]; dsnz = np.where(nz.any(0), nz.argmax(0), 120).astype(np.float32)
    pm28 = np.nanmean(P[ic - 27:ic + 1], 0); rows, tix = [], []
    for h in range(1, 17):
        t = ic + h; k0 = -(-h // 7)
        i4 = [t - 7 * (k0 + j) for j in range(4)]; i8 = [t - 7 * (k0 + j) for j in range(8)]
        d1 = L[i4[0]]; d4 = np.nanmean(L[i4], 0); d8 = np.nanmean(L[i8], 0); logp = np.log1p(P[t])
        f = np.column_stack([store, fam, np.full(n_s, dow[t]), m[7], m[14], m[28], m[56], sd28, cnt28, zsh, dsnz, d1, d4, d8,
                             d4 - m[28], m[7] - m[28], m[56] - m[28], np.full(n_s, h), np.full(n_s, dom[t]), np.full(n_s, dme[t]),
                             logp, pm28, logp - np.log1p(pm28), np.full(n_s, H_nat[t]), H_reg[t][store_ix], H_loc[t][store_ix],
                             np.full(n_s, H_ev[t]), np.full(n_s, H_nat[t - 1]), np.full(n_s, H_nat[t + 1] if t + 1 < len(H_nat) else 0)
                             ]).astype(np.float32)
        rows.append(f); tix.append(np.full(n_s, t))
    return np.vstack(rows), np.concatenate(tix)
def build(cut_idx):
    Xs, Ts = [], []
    for ic in cut_idx:
        X, t = cutoff_block(ic); Xs.append(X); Ts.append(t)
    return np.vstack(Xs), np.concatenate(Ts), np.tile(np.arange(n_s), 16 * len(cut_idx))
WD = pd.Timestamp(CUT).dayofweek      # ngay cat mau huan luyen cung thu voi ngay cat du doan (14/7 la thu Sau, 30/7 la Chu nhat, 15/8 la thu Ba)
def tuesday_cutoffs(a, b): return [DI[d] for d in pd.date_range(a, b) if d.dayofweek == WD]

# %% 3. ma tran thiet ke A (572 cot). Cac khoi bam theo 4 nhan xet ve du lieu:
#  (1) muc rieng chuoi: y = log1p(sales) - TB log1p 28 ngay (muc nen) + one-hot nhom hang, cua hang (khong dung type/cluster/city)
#  (2) lich su gan day cua chinh chuoi: TB 7/14/56 ngay, cung thu 4 tuan, ngay gan nhat (tru muc nen) x nhom do tre h
#  (3) lich: thu x nhom hang, thu x loai cua hang, co dau/giua/cuoi thang (ngay luong) x nhom hang
#  (4) khuyen mai va ngay le: chi cot nho (cong), khuyen mai x nhom hang
type_of = np.zeros(60, int)
for s_, t_ in zip(st.store_nbr, st.type): type_of[s_] = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}[t_]
W = 18 + 20 + 33 + 54 + 16 + 231 + 35 + 33 + 33 + 99 + 1
R = np.ones(W); R[-1] = 0                      # khong phat he so chan
def derive(X):
    g = lambda n: X[:, cix[n]]; m28 = g('m28')
    hist = np.column_stack([g('m7') - m28, g('m14') - m28, g('m56') - m28, g('d4') - m28, g('d1') - m28])
    other = np.column_stack([g('sd28'), g('zsh28'), g('cnt28') / 28, np.log1p(g('dsnz')), g('logp'), g('prel'),
                             np.log1p(g('pm28')), g('dom') / 31, g('dme') / 31])
    flags = np.column_stack([g(n) for n in ['nat_hol', 'reg_hol', 'loc_hol', 'ev', 'hol_prev', 'hol_next']])
    pay = np.column_stack([g('dom') <= 3, (g('dom') >= 14) & (g('dom') <= 16), g('dme') <= 1]).astype(float)
    return hist, other, np.hstack([flags, pay])
Xs_, _, _ = build(tuesday_cutoffs('2015-07-28', '2016-07-26'))
Xs_ = Xs_[~np.isnan(Xs_[:, cix['m28']])]
_a = np.hstack(derive(Xs_)[:2]); MU, SD = np.nanmean(_a, 0), np.nanstd(_a, 0) + 1e-6; del Xs_, _a
def design(X):
    n = len(X); rows = np.arange(n); hist, other, flags = derive(X)
    Z = np.nan_to_num((np.hstack([hist, other]) - MU) / SD); Hs, Os = Z[:, :5], Z[:, 5:]
    h = X[:, cix['h']].astype(int); fm = X[:, cix['family']].astype(int); sto = X[:, cix['store_nbr']].astype(int)
    dw = X[:, cix['dow']].astype(int); g = np.where(h <= 3, 0, np.where(h <= 7, 1, np.where(h <= 11, 2, 3)))
    def oh(idx, width, val=None): return sp.csr_matrix((np.ones(n) if val is None else val, (rows, idx)), shape=(n, width))
    hh = sp.csr_matrix((Hs.ravel(), (np.repeat(rows, 5), np.tile(np.arange(5), n) * 4 + np.repeat(g, 5))), shape=(n, 20))
    A = sp.hstack([sp.csr_matrix(np.hstack([Os, flags])), hh, oh(fm, 33), oh(sto - 1, 54), oh(h - 1, 16), oh(fm * 7 + dw, 231),
                   oh(type_of[sto] * 7 + dw, 35), oh(fm, 33, Os[:, 4]), oh(fm, 33, Hs[:, 3]),
                   oh(fm, 33, flags[:, 6]), oh(fm, 33, flags[:, 7]), oh(fm, 33, flags[:, 8]), oh(np.zeros(n, int), 1)], format='csr')
    assert A.shape[1] == W
    return A

# %% 4. thong ke G = A'A, b = A'y rieng cho tung nhom hang (33) va tung cua hang (54), cong don theo ngay cat thu Ba
GID = {'fam': fam, 'sto': store_ix}; NG = {'fam': 33, 'sto': 54}
def group_stats(ic, tmax=None):
    X, t, sid = build([ic]); y = L[t, sid] - X[:, cix['m28']]; ok = ~np.isnan(y)
    if tmax is not None: ok &= (t <= tmax)
    A = design(X[ok]).astype(np.float64); yo = y[ok].astype(np.float64); so = sid[ok]; out = {}
    for k in NG:
        g = GID[k][so]; G = np.zeros((NG[k], W, W)); b = np.zeros((NG[k], W)); nn = np.zeros(NG[k]); yy = np.zeros(NG[k])
        for j in range(NG[k]):
            ix = np.where(g == j)[0]
            if len(ix) == 0: continue
            Aj = A[ix]; G[j] = (Aj.T @ Aj).toarray(); b[j] = Aj.T @ yo[ix]; nn[j] = len(ix); yy[j] = yo[ix] @ yo[ix]
        out[k] = (G, b, nn, yy)
    return out
def add(a, c): return {k: tuple(x + y for x, y in zip(a[k], c[k])) for k in a}
IC = DI[pd.Timestamp(CUT)]          # ngay cat that su (ngay cuoi cung da biet)
t0 = time.time(); TR = None
for ic in tuesday_cutoffs('2015-07-28', dates[IC - 21]):          # cac ngay cat co du 16 ngay nhan
    s_ = group_stats(ic); TR = s_ if TR is None else add(TR, s_)
for k in (14, 7):                                                  # 1/8 va 8/8: chi lay nhan da biet (<= 15/8)
    TR = add(TR, group_stats(IC - k, tmax=IC))
print('thong ke nhom xong', round(time.time() - t0), 's, so mau', int(TR['fam'][2].sum()), flush=True)

# %% 5. tim w cho tung nhom bang nghiem dong (kem kiem chung gradient descent cho 1 nhom)
def fit(tr, lam):
    G, b, nn, yy = tr; ws = np.zeros((len(nn), W))
    for j in range(len(nn)):
        ws[j] = np.linalg.solve(G[j] + nn[j] * lam * np.diag(R) + 1e-9 * max(nn[j], 1) * np.eye(W), b[j])
    return ws
WS = {'fam': fit(TR['fam'], LAM_FAM), 'sto': fit(TR['sto'], LAM_STO)}
G0, b0, n0, y0 = (x[0] for x in TR['fam'])                          # kiem chung: nhom hang so 0
J0 = lambda w: (w @ G0 @ w - 2 * b0 @ w + y0) / n0 + LAM_FAM * (R * w) @ w
HES = 2 / n0 * G0 + 2 * LAM_FAM * np.diag(R); step = 1 / np.linalg.eigvalsh(HES)[-1]; cvec = 2 / n0 * b0
w = np.zeros(W); yv = w.copy()
for k in range(1, 5001):
    wn = yv - step * (HES @ yv - cvec); yv = wn + k / (k + 3) * (wn - w); w = wn
print('nhom hang 0: J nghiem dong', J0(WS['fam'][0]), '| J gradient descent 5000 vong', J0(w), flush=True)

# %% 6. du doan cua mo hinh tuyen tinh (log1p, 16 x n_s)
X, t, sid = build([IC]); m28 = X[:, cix['m28']]; A = design(X); pred = {}
for k in NG:
    d_ = np.zeros(len(t)); g = GID[k][sid]
    for j in range(NG[k]):
        ix = np.where(g == j)[0]; d_[ix] = A[ix] @ WS[k][j]
    pred[k] = np.where(np.isnan(m28), 0.0, np.maximum(m28 + d_, 0))
PRED_LIN = ((pred['fam'] + pred['sto']) / 2).reshape(16, n_s)
print('tuyen tinh xong', flush=True)

# %% 7. LightGBM: du doan phan lech so voi muc nen 28 ngay (mau: chuoi x ngay cat thu Ba x h)
import lightgbm as lgb
LG_CUTS = tuesday_cutoffs('2015-07-28', dates[IC - 7])
XL, TL, SL, CL = [], [], [], []
for ic in LG_CUTS:
    Xc, tc, sc = build([ic]); XL.append(Xc); TL.append(tc); SL.append(sc); CL.append(np.full(len(tc), ic))
XL = np.vstack(XL); TL = np.concatenate(TL); SL = np.concatenate(SL); CL = np.concatenate(CL)
m28L = XL[:, cix['m28']]; devL = L[TL, SL] - m28L
mk = (CL <= IC - 7) & (TL <= IC) & ~np.isnan(m28L) & ~np.isnan(devL)         # chi dung nhan co ngay <= 15/8
print('LightGBM so mau', int(mk.sum()), flush=True)
LGB_PARAMS = dict(objective='regression', learning_rate=0.08, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.5, bagging_freq=1, max_bin=127, num_threads=os.cpu_count() or 2, verbose=-1, seed=0)
gbm = lgb.train(LGB_PARAMS, lgb.Dataset(XL[mk], devL[mk], categorical_feature=[cix['store_nbr'], cix['family']]), num_boost_round=300)
Xe, te_, se_ = build([IC]); m28e = Xe[:, cix['m28']]
PRED_LGB = np.where(np.isnan(m28e), 0.0, np.maximum(m28e + gbm.predict(Xe), 0)).reshape(16, n_s)
del XL, TL, SL, CL, m28L, devL
print('LightGBM xong', flush=True)

# %% 8. Prophet (moi chuoi mot mo hinh)
try:
    from prophet import Prophet
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'prophet'])
    from prophet import Prophet
from joblib import Parallel, delayed
logging.getLogger('cmdstanpy').disabled = True; logging.getLogger('prophet').disabled = True

# %% 3. ngay le quoc gia (thuc su nghi, khong tinh ngay bi chuyen) lam bang 'holidays' cua Prophet
hol = ho[ho.real & (ho.locale == 'National')][['date', 'description']].rename(columns={'date': 'ds', 'description': 'holiday'})
hol = hol.drop_duplicates().reset_index(drop=True); hol['lower_window'] = 0; hol['upper_window'] = 0
HIST0 = DI[pd.Timestamp('2015-06-01')]        # chi hoc tu 1/6/2015 (nhu cac mo hinh khac cua ta)
H = 16

def fit_one(ds, y, promo, ds_f, promo_f, hol):
    """1 chuoi: tra ve log1p(sales) du doan cho 16 ngay. Cau hinh chon bang kiem dinh:
    bo mua vu nam, them co ngay luong, hieu chinh theo muc 28 ngay cuoi (cong sai so trung binh trong mau cua 28 ngay cuoi)."""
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
    yh = yh + float(np.mean(df.y.values[-28:] - ins))                       # hieu chinh theo muc gan nhat
    lo, hi = np.min(y[-120:]), np.max(y[-120:])                              # khong cho vuot khoi khoang da quan sat gan day
    return np.clip(yh, max(lo, 0), hi)

def forecast(c0, sids, n_jobs=-1):
    """du doan 16 ngay sau ngay cat c0 cho cac chuoi trong sids (chi dung du lieu <= c0). Tra ve (16, len(sids))"""
    out = np.zeros((H, len(sids))); jobs = []; idx = []
    ds_f = dates[c0 + 1:c0 + 1 + H]
    for k, j in enumerate(sids):
        y = L[HIST0:c0 + 1, j]; ok = ~np.isnan(y)
        dead = np.nansum(S_raw[c0 - 14:c0 + 1, j]) == 0          # khong ban gi 15 ngay cuoi -> du doan 0
        if dead: continue
        if ok.sum() < 60:                                          # chuoi qua moi (vd cua hang 52): dung TB 28 ngay
            out[:, k] = np.nan_to_num(np.nanmean(L[c0 - 27:c0 + 1, j])); continue
        pr = np.log1p(P[HIST0:c0 + 1, j])[ok]; prf = np.log1p(P[c0 + 1:c0 + 1 + H, j])
        jobs.append(delayed(fit_one)(dates[HIST0:c0 + 1][ok], y[ok].astype(float), pr, ds_f, prf, hol)); idx.append(k)
    res = Parallel(n_jobs=n_jobs)(jobs)
    for k, r in zip(idx, res): out[:, k] = r
    return out

# %% 9. Prophet du doan 16 ngay roi ghep 3 mo hinh va ghi submission.csv
t0 = time.time(); PRED_PRO = forecast(IC, np.arange(n_s)); print('Prophet xong', n_s, 'chuoi trong', round(time.time() - t0), 's', flush=True)
W_LIN, W_LGB, W_PRO = 0.207, 0.668, 0.125                       # trong so tim bang kiem dinh (bo lan luot tung cua so)
PRED = W_LIN * PRED_LIN + W_LGB * PRED_LGB + W_PRO * PRED_PRO
if MODE != 'final':
    truth = np.full((H, n_s), np.nan); r_ = truth_df.date.map(DI).values - IC - 1
    s_ = np.array([sidx[(a, f)] for a, f in zip(truth_df.store_nbr, truth_df.family)]); truth[r_, s_] = np.log1p(truth_df.sales.values)
    rm = lambda p: round(float(np.sqrt(np.nanmean((p - truth) ** 2))), 4)
    print('RMSLE', dates[IC + 1].date(), '->', dates[IC + H].date(), '| tuyen tinh', rm(PRED_LIN), '| LightGBM', rm(PRED_LGB), '| Prophet', rm(PRED_PRO), '| GHEP 3 mo hinh', rm(PRED))
    json.dump({'mode': MODE, 'hoc_den': str(dates[IC].date()), 'du_doan': [str(dates[IC + 1].date()), str(dates[IC + H].date())],
               'rmsle': {'tuyen_tinh': rm(PRED_LIN), 'lightgbm': rm(PRED_LGB), 'prophet': rm(PRED_PRO), 'ghep_3_mo_hinh': rm(PRED)}},
              open(OUT_DIR + 'scores.json', 'w'), indent=1, ensure_ascii=False)
    pr = truth_df[['id', 'date', 'store_nbr', 'family', 'sales']].copy(); pr['sales_pred'] = np.maximum(np.expm1(PRED[r_, s_]), 0)
    pr.to_csv(OUT_DIR + 'pred.csv', index=False); print('da ghi', OUT_DIR + 'scores.json', 'va pred.csv')
else:
    te_r = te.date.map(DI).values - IC - 1; te_s = np.array([sidx[(a, f)] for a, f in zip(te.store_nbr, te.family)])
    out = pd.DataFrame({'id': te.id.values, 'sales': np.maximum(np.expm1(PRED[te_r, te_s]), 0)})
    assert (out.id.values == ss.id.values).all() and len(out) == 28512 and not out.sales.isna().any() and (out.sales >= 0).all()
    out.to_csv(OUT, index=False)
    print('da ghi', OUT, out.shape, 'TB sales', round(out.sales.mean(), 2))
    out.head()
