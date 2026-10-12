"""Estimators for calibration and verifier controls (#381775 preferential-sampling-site-mean).

Each takes (x, y, v, roads, level) and returns {"site_mean": .., "exceed_frac": ..}.

reference          solution/estimate.py: sparse SPDE joint model (0.1 km grid), size-bias offset, third-order
                   corrected posterior expectations
flawed / natural   (expected to fail on at least one hidden site)
  naive            sample mean; fraction of samples above the level
  voronoi          polygonal declustering: samples weighted by their Voronoi-cell area in the site
  cell_declus      Deutsch cell declustering (cell size minimising the declustered mean), same weights
  ht_kde           inverse-intensity (Hajek) weights from a Gaussian kernel intensity estimate, h = 0.8 km
  kriging          Matern(1) GP fitted by ML ignoring how locations were chosen; kriged site average;
                   area of the kriged map above the level
variants of the reference: its own pipeline (search, bounds, budget) with exactly the named part changed
  spde_nosb        no sub-grid size-bias offset
  spde_mode        both targets read off the posterior-mode map (no skewness correction, plug-in threshold)
  spde_mode_nosb   both of the above
  spde_h02         the full reference on a 0.2 km grid (1.2 km buffer) instead of 0.1 km
  spde_h02_plain   0.2 km grid, posterior-mode map, no offset (the sparse model without any correction)
The blind agents' own programs are graded as controls (control_results.json).
"""
import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import ndtr

try:                                   # staged verifier controls ship the reference as ps_reference.py
    import ps_reference as E
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-381775" / "solution"))
    import estimate as E  # noqa: E402

L = E.SITE


def _out(mean, frac):
    return {"site_mean": float(mean), "exceed_frac": float(frac)}


def _weighted(v, w, level):
    w = w / w.sum()
    return _out((w * v).sum(), (w * (v > level)).sum())


def naive(x, y, v, roads, level):
    return _out(v.mean(), (v > level).mean())


def voronoi(x, y, v, roads, level, G=300):
    g = (np.arange(G) + 0.5) * L / G
    gx, gy = np.meshgrid(g, g, indexing="ij")
    _, idx = cKDTree(np.c_[x, y]).query(np.c_[gx.ravel(), gy.ravel()])
    return _weighted(v, np.bincount(idx, minlength=v.size).astype(float), level)


def cell_declus(x, y, v, roads, level, noff=5):
    best, best_w = np.inf, None
    for c in np.linspace(L / 40, L / 3, 30):
        rng = np.random.default_rng(0)
        W = np.zeros(v.size)
        for _ in range(noff):
            ox, oy = rng.uniform(0, c, 2)
            ci = np.floor((x + ox) / c).astype(int) * 100000 + np.floor((y + oy) / c).astype(int)
            _, inv, cnt = np.unique(ci, return_inverse=True, return_counts=True)
            W += 1.0 / cnt[inv]
        m = (W * v).sum() / W.sum()
        if m < best:
            best, best_w = m, W
    return _weighted(v, best_w, level)


def ht_kde(x, y, v, roads, level, h=0.8):
    P = np.c_[x, y]
    d2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    K = np.exp(-0.5 * d2 / h ** 2) / (2 * np.pi * h ** 2)
    ex = ndtr((L - x) / h) - ndtr(-x / h)
    ey = ndtr((L - y) / h) - ndtr(-y / h)
    return _weighted(v, (ex * ey) / K.sum(1), level)


def kriging(x, y, v, roads, level, m=40):
    P = np.c_[x, y]
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    n = v.size
    one = np.ones(n)

    def fit(th):
        s2, phi, tau = np.exp(th)
        cf = cho_factor(E.matern1(D, s2, phi) + tau ** 2 * np.eye(n), lower=True)
        return cf, (one @ cho_solve(cf, v)) / (one @ cho_solve(cf, one))

    def nll(th):
        try:
            cf, mu = fit(th)
        except np.linalg.LinAlgError:
            return 1e10
        r = v - mu
        return 0.5 * (r @ cho_solve(cf, r)) + np.log(np.diag(cf[0])).sum()
    r = minimize(nll, [np.log(v.var()), np.log(0.5), np.log(0.3 * v.std())], method="L-BFGS-B",
                 bounds=[(-5, 3), (np.log(0.05), np.log(10.0)), (-6, 1)], options={"maxiter": 60})
    cf, mu = fit(r.x)
    s2, phi, _ = np.exp(r.x)
    g = (np.arange(m) + 0.5) * L / m
    gx, gy = np.meshgrid(g, g, indexing="ij")
    Gp = np.c_[gx.ravel(), gy.ravel()]
    Cg = E.matern1(np.sqrt(((Gp[:, None, :] - P[None, :, :]) ** 2).sum(-1)), s2, phi)
    surf = mu + Cg @ cho_solve(cf, v - mu)
    return _out(surf.mean(), (surf > level).mean())


def _reference_with(cls, x, y, v, roads, level):
    """the reference pipeline (same search, bounds, start, budget and warm-start handling) with its model
    class replaced by cls, so a variant differs from the reference in exactly the overridden part."""
    saved = E.SPDEModel
    E.SPDEModel = cls
    try:
        return _out(*E.estimate(x, y, v, roads, level))
    finally:
        E.SPDEModel = saved


class _NoSizeBias(E.SPDEModel):
    def set_offset(self, s2, phi, beta):
        self.off = 0.0


class _ModeMap(E.SPDEModel):
    def targets(self, th, level):
        F = (self.fe[0] + self.s)[self.inside]
        w = self.qw[self.inside] / self.qw[self.inside].sum()
        return float(w @ F), float(w @ (F > level))


class _ModeMapNoSizeBias(_NoSizeBias, _ModeMap):
    pass


class _Coarse(E.SPDEModel):
    def __init__(self, x, y, v, roads):
        super().__init__(x, y, v, roads, h=0.2, buf=1.2)


class _CoarsePlain(_NoSizeBias, _ModeMap, _Coarse):
    pass


def spde_nosb(x, y, v, roads, level):
    return _reference_with(_NoSizeBias, x, y, v, roads, level)


def spde_mode(x, y, v, roads, level):
    return _reference_with(_ModeMap, x, y, v, roads, level)


def spde_mode_nosb(x, y, v, roads, level):
    return _reference_with(_ModeMapNoSizeBias, x, y, v, roads, level)


def spde_h02(x, y, v, roads, level):
    return _reference_with(_Coarse, x, y, v, roads, level)


def spde_h02_plain(x, y, v, roads, level):
    return _reference_with(_CoarsePlain, x, y, v, roads, level)


def reference(x, y, v, roads, level):
    return _out(*E.estimate(x, y, v, roads, level))


ESTIMATORS = {
    "reference": reference,
    "naive": naive,
    "voronoi": voronoi,
    "cell_declus": cell_declus,
    "ht_kde": ht_kde,
    "kriging": kriging,
    "spde_mode": spde_mode,
    "spde_nosb": spde_nosb,
    "spde_mode_nosb": spde_mode_nosb,
    "spde_h02": spde_h02,
    "spde_h02_plain": spde_h02_plain,
}
CHEAP = ("naive", "voronoi", "cell_declus", "ht_kde", "kriging")
SPDE_VARIANTS = ("spde_nosb", "spde_mode", "spde_mode_nosb", "spde_h02", "spde_h02_plain")
