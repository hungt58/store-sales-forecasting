"""Chạy pipeline tham khảo (không sửa mô hình) tại một mốc cắt lịch sử.

python run_fold.py 2017-07-26 [model ...]
Ngày truyền vào là ngày dự báo đầu tiên; mô hình chỉ thấy sales trước ngày này.
Lưu từng thành phần vào artifacts/backtests/folds/<ngày>/ để chạy dở vẫn giữ được.
"""
import sys, os, gc, time, json, resource
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'optimized' / 'ref'))
import torch
from forecast import load_panel
DATA = ROOT / 'data'
H = 16

def fold_panel(full, start):
    if start == 'test':
        return full, None, full.test_start
    c = int(np.where(full.dates == np.datetime64(start, 'D'))[0][0])
    sales = full.sales[:c + H].copy(); truth = sales[c:].copy(); sales[c:] = np.nan
    return replace(full, dates=full.dates[:c + H], sales=sales, promos=full.promos[:c + H].copy(), test_start=c), truth, c

def main(start, models, seed_shift=0, out_root=None):
    out = Path(out_root or ROOT / 'artifacts' / 'backtests' / 'folds') / start
    out.mkdir(parents=True, exist_ok=True)
    full = load_panel(DATA)
    panel, truth, cutoff = fold_panel(full, start)
    dims = (H, len(panel.stores), len(panel.families))
    if truth is not None and not (out / 'truth.npy').exists():
        np.save(out / 'truth.npy', np.log1p(truth.reshape(dims)).astype(np.float32))
    log = out / 'timing.jsonl'
    def record(name, t0):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        with open(log, 'a') as fh:
            fh.write(json.dumps(dict(model=name, seconds=round(time.time() - t0, 1), max_rss_mb=round(rss))) + '\n')
        print(start, name, round(time.time() - t0), 's', round(rss), 'MB', flush=True)
    from deep_schedule import neural_schedule
    t0 = time.time()
    if (out / 'adjusted_promos.npy').exists():
        adjusted = replace(panel, promos=np.load(out / 'adjusted_promos.npy'))
    else:
        adjusted, rep = neural_schedule(panel, DATA, cutoff)
        np.save(out / 'adjusted_promos.npy', adjusted.promos)
        json.dump(rep, open(out / 'repaired.json', 'w'))
        record('schedule', t0)
    s = seed_shift
    jobs = {
        'p_open': lambda: __import__('deep_panel_open').predict_open_probability(panel, cutoff, seed=2026 + s, run_lengths=True),
        'hurdle': lambda: __import__('deep_panel_hurdle').predict_hurdle(adjusted, DATA, cutoff, seed=411 + s, adjust_schedule=False),
        'hurdle_matched': lambda: __import__('deep_panel_hurdle').predict_hurdle(adjusted, DATA, cutoff, steps=3900, seed=892 + s, matched=True, adjust_schedule=False),
        'direct': lambda: __import__('deep_direct').predict_direct(adjusted, DATA, cutoff, device='cpu', seed=271 + s),
        'store': lambda: __import__('deep_store').predict_store(adjusted, DATA, cutoff, seed=715 + s),
        'factor': lambda: __import__('deep_panel').predict_panel(adjusted, DATA, cutoff, seed=161 + s, adjust_schedule=False)[0],
        'adaptive_calendar': lambda: __import__('deep_calendar_adaptive').predict_adaptive(adjusted, DATA, cutoff, seed=919 + s),
        'graph': lambda: __import__('deep_retrieval_family').predict_family_graph(adjusted, DATA, cutoff, seed=721 + s, steps=4000, samples=52000, adaptive=True),
    }
    for name in models or list(jobs):
        target = out / f'{name}.npy'
        if target.exists():
            continue
        t0 = time.time()
        raw = jobs[name]()
        if name == 'p_open':
            arr = raw.astype(np.float32)
        else:
            assert np.isfinite(raw).all() and (raw >= 0).all()
            arr = np.log1p(raw.astype(np.float64)).reshape(dims).astype(np.float32)
        np.save(target, arr)
        record(name, t0)
        del raw; gc.collect()

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    shift = int(os.environ.get('SEED_SHIFT', '0'))
    main(args[0], args[1:], shift, os.environ.get('OUT_ROOT'))
