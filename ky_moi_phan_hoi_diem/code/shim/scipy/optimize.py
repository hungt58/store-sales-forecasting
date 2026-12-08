"""Thay thế tối giản cho scipy.optimize.minimize (VM không có scipy).
Chỉ hỗ trợ đúng trường hợp dùng trong blendlab: bounds [0,1], ràng buộc sum(w)=1 -> tối ưu trên đơn hình
bằng projected gradient (gradient sai phân trung tâm) + backtracking."""
import numpy as np
class _R:  # giống OptimizeResult
    def __init__(s, x, fun): s.x = x; s.fun = fun; s.success = True
def _proj(v):
    u = np.sort(v)[::-1]; css = np.cumsum(u); k = np.arange(1, len(v) + 1)
    rho = np.nonzero(u * k > (css - 1))[0][-1]; th = (css[rho] - 1) / (rho + 1.0)
    return np.maximum(v - th, 0)
def minimize(fun, x0, bounds=None, constraints=None, method=None, iters=400, tol=1e-11, **kw):
    x = _proj(np.asarray(x0, float)); f = fun(x); n = len(x); eps = 1e-6; step = 1.0
    for it in range(iters):
        g = np.empty(n)
        for i in range(n):
            e = np.zeros(n); e[i] = eps; g[i] = (fun(x + e) - fun(x - e)) / (2 * eps)
        while True:
            xn = _proj(x - step * g); fn = fun(xn)
            if fn <= f - 1e-4 * g @ (x - xn) or step < 1e-12: break
            step *= 0.5
        if f - fn < tol: x, f = (xn, fn) if fn < f else (x, f); break
        x, f = xn, fn; step *= 2.0
    return _R(x, f)
