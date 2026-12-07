"""Chấm backtest: từng mô hình, baseline, các cách ensemble và hậu xử lý p_open.

python evaluate.py            -> artifacts/backtests/results.md, results.json, per_family.csv, per_horizon.csv

Mọi phép fit trọng số đều kiểu "expanding window": khi chấm fold k chỉ dùng các fold
có ngày cuối trước ngày đầu của fold k. Fold đầu tiên không có fold nào trước nên chỉ
dùng để fit, không được chấm trong cột "OOS".
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'optimized' / 'ref'))
BT = ROOT / 'artifacts' / 'backtests'
MODELS = ['hurdle', 'hurdle_matched', 'direct', 'store', 'factor', 'adaptive_calendar', 'graph']
FOLDS = ['2016-08-17', '2017-04-26', '2017-05-12', '2017-05-28', '2017-06-13',
         '2017-06-29', '2017-07-15', '2017-07-31']
FROZEN = np.load(ROOT / 'optimized' / 'ref' / 'frozen_w.npy')
H = 16


def rmsle(z, y):
    ok = np.isfinite(y)
    return float(np.sqrt(np.mean((z[ok] - y[ok]) ** 2)))


def load_seed(fold, sub):
    d = BT / sub / fold
    if not all((d / f'{m}.npy').exists() for m in MODELS):
        return None
    return np.stack([np.load(d / f'{m}.npy') for m in MODELS]).astype(np.float64)


def load_fold(fold):
    d = BT / 'folds' / fold
    seeds = [s for s in (load_seed(fold, sub) for sub in ('folds', 'folds_s2', 'folds_s3')) if s is not None]
    y = np.load(d / 'truth.npy').astype(np.float64)
    p = np.load(d / 'p_open.npy').astype(np.float64)
    return dict(F=seeds[0], seeds=seeds, y=y, p=p, fold=fold)


# ---------- baselines (chỉ dùng sales trước ngày cắt) ----------
_panel = None


def baselines(fold):
    global _panel
    if _panel is None:
        from forecast import load_panel
        _panel = load_panel(ROOT / 'data')
    P = _panel
    c = int(np.where(P.dates == np.datetime64(fold, 'D'))[0][0])
    logs = np.log1p(P.sales[:c])            # NaN ở ngày không có dòng (25/12)
    ns, nf = len(P.stores), len(P.families)
    naive, dow4, mean14 = (np.zeros((H, ns * nf)) for _ in range(3))
    for h in range(H):
        naive[h] = logs[c + h - 7 * (h // 7 + 1)]
        dow4[h] = np.nanmean(np.stack([logs[c + h % 7 - 7 * k] for k in range(1, 5)]), 0)
    m14 = np.nanmean(logs[c - 14:c], 0)
    mean14[:] = m14
    sh = (H, ns, nf)
    return dict(naive_7=np.nan_to_num(naive).reshape(sh), dow_mean_4w=np.nan_to_num(dow4).reshape(sh),
                mean_14d=np.nan_to_num(mean14).reshape(sh))


def history_zero_mask(fold, days):
    """True cho chuỗi có sales = 0 suốt `days` ngày trước ngày cắt."""
    global _panel
    c = int(np.where(_panel.dates == np.datetime64(fold, 'D'))[0][0])
    s = np.nan_to_num(_panel.sales[c - days:c])
    return (s.sum(0) == 0).reshape(len(_panel.stores), len(_panel.families))


def future_promo(fold):
    c = int(np.where(_panel.dates == np.datetime64(fold, 'D'))[0][0])
    return _panel.promos[c:c + H].reshape(H, len(_panel.stores), len(_panel.families))


# ---------- ensemble ----------
def project_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1
    k = np.nonzero(u - css / np.arange(1, len(v) + 1) > 0)[0][-1]
    return np.maximum(v - css[k] / (k + 1), 0)


def simplex_ls(G, b, prior=None, lam=0.0, iters=3000):
    m = len(b)
    w = np.full(m, 1 / m) if prior is None else prior.copy()
    step = 1 / (2 * (np.linalg.eigvalsh(G).max() + lam) + 1e-12)
    for _ in range(iters):
        g = 2 * G @ w - 2 * b + (2 * lam * (w - prior) if prior is not None else 0)
        w = project_simplex(w - step * g)
    return w


def gram(folds, fam=None):
    G = 0; b = 0; n = 0
    for d in folds:
        F, y = d['Fuse'] * d['p'][None, :, :, None], d['y']
        if fam is not None:
            F, y = F[..., fam], y[..., fam]
        X = F.reshape(F.shape[0], -1); t = y.ravel(); ok = np.isfinite(t)
        X, t = X[:, ok], t[ok]
        G = G + X @ X.T; b = b + X @ t; n += len(t)
    return G / n, b / n


def fit_weights(prior_folds, mode, lam=0.0):
    if mode == 'global':
        G, b = gram(prior_folds)
        return np.tile(simplex_ls(G, b), (33, 1))
    G, b = gram(prior_folds)
    wg = simplex_ls(G, b)
    W = np.zeros((33, len(MODELS)))
    for f in range(33):
        Gf, bf = gram(prior_folds, f)
        W[f] = simplex_ls(Gf, bf, prior=wg, lam=lam)
    return W


def combine(W, F):
    return np.einsum('mhsf,fm->hsf', F, W)


# ---------- main ----------
def main():
    data = [load_fold(f) for f in FOLDS if (BT / 'folds' / f / 'graph.npy').exists()]
    for d in data:
        d['Fuse'] = d['F']
        d['base'] = baselines(d['fold'])
    names = [d['fold'] for d in data]
    rows = {}

    def put(key, fold, val):
        rows.setdefault(key, {})[fold] = val

    for d in data:
        f, F, y, p = d['fold'], d['F'], d['y'], d['p']
        for k, z in d['base'].items():
            put('baseline: ' + k, f, rmsle(z, y))
        for i, m in enumerate(MODELS):
            put('model: ' + m, f, rmsle(F[i], y))
        ref = combine(FROZEN, F)
        put('REF frozen family weights x p_open (notebook gốc)', f, rmsle(ref * p[:, :, None], y))
        put('frozen weights, bỏ p_open', f, rmsle(ref, y))
        put('frozen weights, p_open ngưỡng 0.5', f, rmsle(ref * (p >= .5)[:, :, None], y))
        put('trung bình đều 7 mạng x p_open', f, rmsle(F.mean(0) * p[:, :, None], y))
        put('trung vị 7 mạng x p_open', f, rmsle(np.median(F, 0) * p[:, :, None], y))
        if len(d['seeds']) > 1:
            Fs = np.mean(d['seeds'], 0)
            put(f'frozen x p_open, TB {len(d["seeds"])} seed', f, rmsle(combine(FROZEN, Fs) * p[:, :, None], y))
            put(f'TB đều 7 mạng x p_open, TB {len(d["seeds"])} seed', f, rmsle(Fs.mean(0) * p[:, :, None], y))
        # quy tắc chuỗi ngủ: 0 nếu không bán N ngày và không có khuyến mãi ngày đó
        pr = future_promo(f)
        for N in (21, 56):
            dead = history_zero_mask(f, N)[None] & (pr == 0)
            put(f'REF + ép 0 chuỗi không bán {N} ngày (không KM)', f, rmsle(np.where(dead, 0, ref * p[:, :, None]), y))

    # expanding-window fits
    for i, d in enumerate(data):
        prior = data[:i]
        if not prior:
            continue
        F, y, p = d['F'], d['y'], d['p']
        for mode, lam in (('global', 0), ('family', 0.0), ('family', 0.01), ('family', 0.05)):
            W = fit_weights(prior, mode, lam)
            key = 'OOS fit trọng số ' + ('chung 7 mạng' if mode == 'global' else f'theo family, lam={lam}')
            put(key + ' x p_open', d['fold'], rmsle(combine(W, F) * p[:, :, None], y))
            if len(d['seeds']) > 1 and all(len(x['seeds']) > 1 for x in prior):
                for x in prior:
                    x['Fuse'] = np.mean(x['seeds'], 0)
                W = fit_weights(prior, mode, lam)
                put(key + f' x p_open, TB seed', d['fold'], rmsle(combine(W, np.mean(d['seeds'], 0)) * p[:, :, None], y))
                for x in prior:
                    x['Fuse'] = x['F']

    # tổng hợp: cột OOS = các fold có ít nhất một fold trước đó
    oos = names[1:]
    out = []
    for key, v in rows.items():
        all_mean = np.mean([v[f] for f in names if f in v]) if all(f in v for f in names) else np.nan
        oos_mean = np.mean([v[f] for f in oos if f in v]) if all(f in v for f in oos) else np.nan
        out.append((key, v, all_mean, oos_mean))
    lines = ['| Cấu hình | ' + ' | '.join(names) + ' | TB tất cả | TB OOS (bỏ fold đầu) |',
             '|---|' + '---|' * (len(names) + 2)]
    for key, v, a, o in out:
        cells = [f'{v[f]:.5f}' if f in v else '—' for f in names]
        lines.append(f'| {key} | ' + ' | '.join(cells) + f' | {a:.5f} | {o:.5f} |'.replace('nan', '—'))
    (BT / 'results.md').write_text('\n'.join(lines) + '\n')
    json.dump({k: v for k, v, _, _ in out}, open(BT / 'results.json', 'w'), indent=1)
    print('\n'.join(lines))

    # p_open: hiệu chỉnh
    cal = []
    for d in data:
        opened = (np.nan_to_num(d['y']).sum(-1) > 0)
        p = d['p']
        cal.append(dict(fold=d['fold'], store_days=int(p.size), closed=int((~opened).sum()),
                        p_min=float(p.min()), p_mean_when_closed=float(p[~opened].mean()) if (~opened).any() else None,
                        p_mean_when_open=float(p[opened].mean()), n_p_below_0_9=int((p < .9).sum()),
                        brier=float(np.mean((p - opened) ** 2))))
    json.dump(cal, open(BT / 'p_open_calibration.json', 'w'), indent=1)
    print(json.dumps(cal, indent=1))

    # theo family / theo ngày dự báo cho REF
    fam = _panel.families
    per_f = np.zeros((len(data), 33)); per_h = np.zeros((len(data), H))
    for i, d in enumerate(data):
        e = (combine(FROZEN, d['F']) * d['p'][:, :, None] - d['y']) ** 2
        per_f[i] = np.sqrt(np.nanmean(e, (0, 1))); per_h[i] = np.sqrt(np.nanmean(e, (1, 2)))
    with open(BT / 'per_family_ref.csv', 'w') as fh:
        fh.write('family,' + ','.join(names) + ',mean\n')
        for j in range(33):
            fh.write(f'"{fam[j]}",' + ','.join(f'{x:.4f}' for x in per_f[:, j]) + f',{per_f[:, j].mean():.4f}\n')
    with open(BT / 'per_horizon_ref.csv', 'w') as fh:
        fh.write('horizon_day,' + ','.join(names) + ',mean\n')
        for h in range(H):
            fh.write(f'{h + 1},' + ','.join(f'{x:.4f}' for x in per_h[:, h]) + f',{per_h[:, h].mean():.4f}\n')


if __name__ == '__main__':
    main()
