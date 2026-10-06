"""Alternative estimators of H used for calibration and as verifier controls.

Each takes a (days x 391) matrix of log prices and returns an estimate of H.

flawed (should fail):
  gjr_rv5        Gatheral-Jaisson-Rosenbaum (2018) log-variogram regression on log 5-minute RV
                 (the textbook "volatility is rough" estimator, as published)
  gjr_robust     the same regression on the reference noise- and jump-robust proxy
                 (fixes the proxy, ignores its measurement error and the daily averaging)
  whittle_point  Whittle with a measurement-noise term but a *point-sampled* fOU (no daily averaging)
  whittle_nonoise Whittle with daily averaging but no measurement-noise term
positive variants (should pass):
  whittle_box    reference Whittle with a uniform (boxcar) daily average instead of the
                 estimated intraday weights
  whittle_rk     boxcar Whittle on a different proxy: a one-minute Parzen realized kernel with its
                 own jump filter
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

try:                                   # staged verifier controls ship the reference as rv_reference.py
    import rv_reference as E
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "solution"))
    import estimate as E  # noqa: E402


def _vario(y, L):
    return np.array([np.mean((y[l:] - y[:-l]) ** 2) for l in range(1, L + 1)])


def gjr(y, L=20):
    lags = np.arange(1, L + 1)
    return float(np.polyfit(np.log(lags), np.log(_vario(y, L)), 1)[0] / 2)


def gjr_rv5(logp):
    r5 = np.diff(logp[:, ::5], axis=1)
    rv = (r5 ** 2).sum(axis=1)
    return gjr(np.log(np.maximum(rv, 1e-12)))


def gjr_robust(logp):
    y, _ = E.daily_proxy(logp)
    return gjr(y)


def _whittle_custom(y, transfer_fn, noise=True):
    y = y - y.mean()
    n = len(y)
    per = np.abs(np.fft.rfft(y)) ** 2 / (2 * np.pi * n)
    lam = 2 * np.pi * np.arange(len(per)) / n
    per, lam = per[1:-1], lam[1:-1]
    om = lam[:, None] + 2 * np.pi * np.arange(-E.N_ALIAS, E.N_ALIAS + 1)[None, :]
    om = np.where(om == 0, 1e-12, om)
    tr = transfer_fn(om)

    def f(th):
        H, eta, kappa = th[0], np.exp(th[1]), np.exp(th[2])
        s2 = np.exp(th[3]) if noise else 0.0
        sx = eta ** 2 * E.c_h(H) * np.abs(om) ** (1 - 2 * H) / (om ** 2 + kappa ** 2) * tr
        return 4 * sx.sum(axis=1) + s2 / (2 * np.pi)

    obj = lambda th: np.mean(np.log(f(th)) + per / f(th))
    bounds = [(0.01, 0.95), (-5.0, 1.5), (np.log(1e-4), np.log(2.0))] + ([(-12.0, 1.0)] if noise else [])
    best = None
    for H0 in (0.07, 0.2, 0.4):
        x0 = [H0, np.log(0.3), np.log(0.02)] + ([np.log(0.01)] if noise else [])
        r = minimize(obj, x0, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    return float(best.x[0])


def whittle_point(logp):
    y, _ = E.daily_proxy(logp)
    return _whittle_custom(y, lambda om: np.ones_like(om))


def whittle_nonoise(logp):
    y, _ = E.daily_proxy(logp)
    return _whittle_custom(y, lambda om: np.sinc(om / (2 * np.pi)) ** 2, noise=False)


def whittle_box(logp):
    y, _ = E.daily_proxy(logp)
    return _whittle_custom(y, lambda om: np.sinc(om / (2 * np.pi)) ** 2)


# ---------------------------------------------------------------- realized-kernel Whittle (positive variant)
def _parzen(x):
    x = np.abs(x)
    return np.where(x <= 0.5, 1 - 6 * x ** 2 + 6 * x ** 3, np.where(x <= 1, 2 * (1 - x) ** 3, 0.0))


def realized_kernel(logp, bandwidth=12):
    """Parzen realized kernel on one-minute returns (Barndorff-Nielsen et al. 2008), after zeroing
    returns larger than 6 x (day scale x minute-of-day scale) as jumps."""
    r = np.diff(logp, axis=1)
    day = np.median(np.abs(r), axis=1, keepdims=True)
    mod = np.median(np.abs(r) / day, axis=0, keepdims=True)
    r = np.where(np.abs(r) > 6 * day * mod, 0.0, r)
    rk = (r ** 2).sum(axis=1)
    for h in range(1, bandwidth + 1):
        rk = rk + 2 * _parzen(h / (bandwidth + 1)) * (r[:, h:] * r[:, :-h]).sum(axis=1)
    return np.log(np.maximum(rk, 0.25 * (r ** 2).sum(axis=1)))


def whittle_rk(logp):
    return _whittle_custom(realized_kernel(logp), lambda om: np.sinc(om / (2 * np.pi)) ** 2)


def reference(logp):
    y, w = E.daily_proxy(logp)
    return float(E.whittle(y, w)[0])


ESTIMATORS = {
    "reference": reference,
    "whittle_box": whittle_box,
    "whittle_rk": whittle_rk,
    "gjr_rv5": gjr_rv5,
    "gjr_robust": gjr_robust,
    "whittle_point": whittle_point,
    "whittle_nonoise": whittle_nonoise,
}
