import numpy as np
from scipy.optimize import least_squares
_lw = np.linspace(np.log(1e-7), np.log(2e3), 2500)
_w = np.exp(_lw); _dlw = _lw[1] - _lw[0]
_sinc2w = (np.sin(_w / 2) / (_w / 2)) ** 2 * _w
_cache = {}

def _cosmat(ks):
    key = (len(ks), float(ks[0]), float(ks[-1]))
    if key not in _cache:
        _cache[key] = 1 - np.cos(np.outer(ks, _w))
    return _cache[key]

def model_vario(ks, H, kappa):
    """Variogram of unit-block averages of a stationary fOU (unit amplitude, kappa per block)."""
    f = _w ** (1 - 2 * H) / (kappa ** 2 + _w ** 2) * _sinc2w
    return 4 * (_cosmat(ks) @ f) * _dlw

def fit_fou(V, ks):
    """Fit V(k) = nugget + A * fOU_block_variogram(k; H, kappa) + C k^2 (smooth slow component)."""
    ks = np.asarray(ks, float)
    def res(th):
        e, lA, H, lk, lC = th
        m = e + np.exp(lA) * model_vario(ks, H, np.exp(lk)) + np.exp(lC) * ks ** 2
        return (V - m) / V
    best = None
    for H0 in (0.08, 0.2, 0.35):
        for lk0 in (np.log(1e-4), np.log(1e-2)):
            mv = model_vario(ks[:1], H0, np.exp(lk0))[0]
            x0 = [V[0] * 0.5, np.log(V[0] * 0.5 / mv), H0, lk0, np.log(1e-7)]
            try:
                sol = least_squares(res, x0, bounds=([0, -60, 0.01, np.log(1e-7), -40],
                                                     [np.inf, 60, 0.99, np.log(5.0), 5]))
            except Exception:
                continue
            if best is None or sol.cost < best.cost:
                best = sol
    return best.x
