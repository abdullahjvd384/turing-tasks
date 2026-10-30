"""Alternative estimators of H used for calibration and as verifier controls.

Each takes a (days x 391) matrix of prices and returns an estimate of H, the small-scale
roughness exponent of log-volatility X = Y + Z (Y rough fOU, Z smooth multi-week component).
The microstructure-noise level changes from day to day in some datasets.

correct (should pass):
  reference      the reference solution (solution/estimate.py): 30-minute block proxies from
                 sparse returns, exact block-averaged variogram fitted at lags of 30 min to 1 day
  vario_15min    the same on 15-minute blocks (lags 15 min to 1 day)
  vario_hourly   the same on 65-minute blocks (lags 65 min to 1 day)
flawed (should fail):
  quick_trial    the quick blind agent's program for this version (1-minute returns, rolling
                 21-day noise level, variogram up to 5 days with a smooth-component term),
                 unmodified
  fullband_block the careful blind agent's program for the first version (30-minute blocks,
                 fOU spectrum fitted over all frequencies), unmodified
  perday_1min    the reference with 1-minute returns and a per-day noise estimate
  pooled_1min    the reference with 1-minute returns and one noise level for all days
  fullband_daily the first version's reference: daily proxy, full-band fOU Whittle
  gjr_rv5        Gatheral-Jaisson-Rosenbaum (2018) log-variogram regression on log 5-minute RV
  gjr_robust     the same regression on the noise- and jump-robust daily proxy
correct, structurally independent (the tolerance rationale's second method):
  quick_trial_final  the quick blind agent's program for the final statement (blind_trial_quick_final/),
                 unmodified: cross-variogram of interleaved 5-minute halves, short lags
informational (reported, not used as a trap):
  whittle_band   the frequency-domain alternative: Whittle likelihood of the aliased block-averaged
                 fOU spectrum restricted to frequencies above 0.5 rad/day (correct on the
                 multi-week sets, but unstable when the noise level changes from day to day)
"""
import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(staged, repo_path):
    """controls are staged with the modules next to variants.py; in the repo they live elsewhere"""
    try:
        return importlib.import_module(staged)
    except ImportError:
        spec = importlib.util.spec_from_file_location(staged, repo_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[staged] = mod
        spec.loader.exec_module(mod)
        return mod


# in the repo the reference is tasks/task-381774/solution/estimate.py; staged controls ship it as
# rv_reference.py next to this file (and /root/estimator has too few parents for the repo path)
_REPO_REF = (HERE.parents[2] / "tasks" / "task-381774" / "solution" / "estimate.py"
             if len(HERE.parents) > 2 else HERE / "rv_reference.py")
R = _load("rv_reference", _REPO_REF)
B = _load("fullband_block", HERE / "blind_trial" / "estimate.py")
D = _load("daily_whittle", HERE / "daily_whittle.py")
W = _load("whittle_band", HERE / "whittle_band.py")
sys.path.insert(0, str(HERE / "blind_trial_quick"))          # its helpers are core.py / model.py
QE = _load("quick_trial", HERE / "blind_trial_quick" / "estimate.py")
# the quick blind agent's program for the FINAL statement (independent implementation: cross-variogram of
# interleaved 5-minute halves); only present in the repo and when staged as its own control, so optional here
try:
    QF = _load("quick_trial_final", HERE / "blind_trial_quick_final" / "estimate.py")
except (ImportError, FileNotFoundError, OSError):
    QF = None


# ---------------------------------------------------------------- correct
def reference(P):
    return float(R.estimate_from_prices(P))


def vario_15min(P):
    return float(R.estimate_from_prices(P, k=26, max_lag=26))


def vario_hourly(P):
    return float(R.estimate_from_prices(P, k=6, max_lag=6))


# ---------------------------------------------------------------- flawed
def quick_trial(P):
    load = QE.load
    QE.load = lambda path: P
    try:
        return float(QE.estimate("unused"))
    finally:
        QE.load = load


def fullband_block(P):
    return float(B.estimate_from_prices(P)[0])


def _perday(rc, P, use):
    return np.maximum(-(rc[:, 1:] * rc[:, :-1]).mean(1), 0.0), (float("nan"), float("nan"))


def perday_1min(P):
    saved = R.noise_model
    R.noise_model = _perday
    try:
        return float(R.estimate_from_prices(P, q_choices=(1,)))
    finally:
        R.noise_model = saved


def pooled_1min(P):
    return float(R.estimate_from_prices(P, q_choices=(1,)))


def fullband_daily(P):
    y, w = D.daily_proxy(np.log(P))
    return float(D.whittle(y, w)[0])


def _gjr(y, L=20):
    lags = np.arange(1, L + 1)
    vario = np.array([np.mean((y[m:] - y[:-m]) ** 2) for m in lags])
    return float(np.polyfit(np.log(lags), np.log(vario), 1)[0] / 2)


def gjr_rv5(P):
    r5 = np.diff(np.log(P)[:, ::5], axis=1)
    return _gjr(np.log(np.maximum((r5 ** 2).sum(axis=1), 1e-12)))


def gjr_robust(P):
    y, _ = D.daily_proxy(np.log(P))
    return _gjr(y)


# ---------------------------------------------------------------- informational
def whittle_band(P):
    return float(W.estimate_from_prices(P)[0])


def quick_trial_final(price):
    """Blind agent C's program for the final statement, unmodified (blind_trial_quick_final/estimate.py):
    cross-variogram of log realized variance of two interleaved 5-minute halves per 30-minute block,
    day-level multiplicative noise correction, lags up to 1-2 days. Written without sight of the
    reference: the structurally independent correct implementation used for the tolerance rationale."""
    if QF is None:
        raise RuntimeError("blind_trial_quick_final/estimate.py is not available here")
    H, _ = QF.estimate(np.log(np.asarray(price, float)))
    return float(min(max(H, 0.01), 0.99))


ESTIMATORS = {
    "reference": reference,
    "vario_15min": vario_15min,
    "vario_hourly": vario_hourly,
    "quick_trial": quick_trial,
    "fullband_block": fullband_block,
    "perday_1min": perday_1min,
    "pooled_1min": pooled_1min,
    "fullband_daily": fullband_daily,
    "gjr_rv5": gjr_rv5,
    "gjr_robust": gjr_robust,
    "whittle_band": whittle_band,
    "quick_trial_final": quick_trial_final,
}
