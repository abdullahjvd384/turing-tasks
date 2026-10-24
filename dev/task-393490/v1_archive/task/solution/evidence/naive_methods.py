"""Crux-omitting estimators (negative controls) for task 393490. Each takes (segs, conds, target, a, b), where
segs are the observed traces and conds the (force_pN, interval_ms) of each trajectory, and returns
(tau_ab_ms, tau_ba_ms) at the target force.

  dwell_bell   per-force MFPTs from the traces (5-sample running mean, hysteresis at a and b: mean stay
               "last at a" until b and back, renewal estimate), extrapolated with Bell's law (ln tau linear in f)
  dwell_dhs    the same per-force MFPTs, extrapolated with the Dudko-Hummer-Szabo law (nu = 2/3, cubic barrier)
  dwell_quad   the same, ln tau quadratic in f
  hist_km      landscape from the force-tilted histograms of the raw traces (no deconvolution), D(x) from the
               Kramers-Moyal second moment of the increments, closed-form MFPT
  km_deconv    the strongest generic nonparametric route: noise SD from the increment autocovariances, landscape
               from the Richardson-Lucy-deconvolved histograms, D(x) from the noise-corrected Kramers-Moyal moment
  const_d      the reference's exact likelihood with a position-independent diffusivity (a simpler variant that
               PASSES on the final hidden files: position-dependent D is not a crux at these designs)
  no_noise     the reference's exact likelihood with the measurement noise fixed at 0.05 nm (traces read as x)
"""
import math

import numpy as np
from scipy.optimize import minimize

KT = 4.11


def _quad_mfpt(x, U, D, a, b):
    m = U.min()
    w = np.exp(-(U - m))
    cw = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(x))])
    sel = (x >= a) & (x <= b)
    g = np.exp(U[sel] - m) / D[sel]
    return float(np.trapz(g * cw[sel], x[sel])), float(np.trapz(g * (cw[-1] - cw[sel]), x[sel]))


# ------------------------------------------------------------------ per-force dwell analysis + extrapolation
def dwell_times(y, dt, a, b, win=5):
    """Renewal estimate of the mean first-passage times a -> b and b -> a from one trace: the smoothed trace's
    hysteresis state (last threshold reached), time in each state / number of completed passages."""
    ys = np.convolve(y, np.ones(win) / win, mode="same")
    state = np.full(len(ys), -1)
    cur = -1
    for k, v in enumerate(ys):
        if v <= a:
            cur = 0
        elif v >= b:
            cur = 1
        state[k] = cur
    ok = state >= 0
    s = state[ok]
    n_ab = int(((s[:-1] == 0) & (s[1:] == 1)).sum()); n_ba = int(((s[:-1] == 1) & (s[1:] == 0)).sum())
    t_a = (s == 0).sum() * dt; t_b = (s == 1).sum() * dt
    return t_a / max(n_ab, 1), t_b / max(n_ba, 1)


def _per_force(segs, conds, a, b):
    by = {}
    for y, (f, dt) in zip(segs, conds):
        by.setdefault(f, []).append(dwell_times(y, dt, a, b))
    F = np.array(sorted(by))
    T = np.array([np.mean(by[f], axis=0) for f in F])
    return F, T


def _dhs(F, lt, ft, nu=2 / 3):
    f = F / KT
    s = 1.0 if np.polyfit(f, lt, 1)[0] > 0 else -1.0

    def model(p, ff):
        l0, lx, ldg = p
        x = s * math.exp(lx); dg = math.exp(ldg)
        r = np.maximum(1 - nu * ff * x / dg, 1e-9)
        return l0 - ((1 / nu - 1) * np.log(r) + dg * (1 - r ** (1 / nu)))

    best = None
    for lx0 in np.log([1, 3, 6, 10]):
        for ldg0 in np.log([5, 10, 20, 40]):
            r = minimize(lambda p: ((model(p, f) - lt) ** 2).sum(), [lt.mean(), lx0, ldg0], method="Nelder-Mead",
                         options=dict(maxiter=4000, xatol=1e-8, fatol=1e-12))
            if best is None or r.fun < best.fun:
                best = r
    return float(model(best.x, np.array([ft / KT]))[0])


def dwell_bell(segs, conds, target, a, b):
    F, T = _per_force(segs, conds, a, b)
    return tuple(math.exp(np.polyval(np.polyfit(F, np.log(T[:, j]), 1), target)) for j in range(2))


def dwell_quad(segs, conds, target, a, b):
    F, T = _per_force(segs, conds, a, b)
    return tuple(math.exp(np.polyval(np.polyfit(F, np.log(T[:, j]), 2), target)) for j in range(2))


def dwell_dhs(segs, conds, target, a, b):
    F, T = _per_force(segs, conds, a, b)
    # tau_ab falls with force (unfolding), tau_ba rises; the DHS form is applied to the rate 1 / tau
    return tuple(math.exp(-_dhs(F, -np.log(T[:, j]), target)) for j in range(2))


# ------------------------------------------------------------------ histogram / Kramers-Moyal routes
def _grid(segs, h=0.25):
    allY = np.concatenate(segs)
    lo, hi = np.quantile(allY, 0.0005), np.quantile(allY, 0.9995)
    edges = np.arange(lo, hi + h, h)
    return edges, 0.5 * (edges[1:] + edges[:-1]), h


def _km_d(segs, conds, edges, x, s2):
    m2 = np.zeros(len(x)); cnt = np.zeros(len(x))
    for y, (_, dt) in zip(segs, conds):
        d = np.diff(y)
        bi = np.clip(np.searchsorted(edges, y[:-1]) - 1, 0, len(x) - 1)
        np.add.at(m2, bi, (d ** 2 - 2 * s2) / (2 * dt)); np.add.at(cnt, bi, 1)
    good = cnt > 30
    D = np.where(good, m2 / np.maximum(cnt, 1), np.nan)
    D = np.interp(x, x[good], D[good])
    return np.maximum(D, 0.05)


def hist_km(segs, conds, target, a, b):
    edges, x, h = _grid(segs)
    acc = np.zeros(len(x)); wt = np.zeros(len(x))
    for y, (f, _) in zip(segs, conds):
        hc, _ = np.histogram(y, edges)
        acc += (-np.log((hc + 0.5) / hc.sum()) + f * x / KT) * hc; wt += hc
    G = acc / np.maximum(wt, 1)
    D = _km_d(segs, conds, edges, x, 0.0)
    return _quad_mfpt(x, G - target * x / KT, D, a, b)


def noise_sd(segs):
    """Noise SD from the first three autocovariances of the increments (x locally AR(1))."""
    c0 = c1 = c2 = 0.0; n = 0
    for y in segs:
        d = np.diff(y); d = d - d.mean()
        c0 += (d * d).sum(); c1 += (d[1:] * d[:-1]).sum(); c2 += (d[2:] * d[:-2]).sum(); n += len(d)
    c0, c1, c2 = c0 / n, c1 / n, c2 / n
    ur = max(c1 + c0 / 2, 1e-3 * c0)
    r = float(np.clip(1 + c2 / ur, 0.05, 0.95))
    return math.sqrt(max(c0 / 2 - ur / r, 1e-4))


def km_deconv(segs, conds, target, a, b, iters=200):
    edges, x, h = _grid(segs)
    sig = noise_sd(segs)
    K = np.exp(-0.5 * ((x[:, None] - x[None, :]) / sig) ** 2); K /= K.sum(0, keepdims=True)
    acc = np.zeros(len(x)); wt = np.zeros(len(x))
    for y, (f, _) in zip(segs, conds):
        hc, _ = np.histogram(y, edges)
        obs = (hc + 0.5) / (hc + 0.5).sum()
        p = obs.copy()
        for _ in range(iters):                                   # Richardson-Lucy deconvolution
            p = p * (K.T @ (obs / np.maximum(K @ p, 1e-300)))
        acc += (-np.log(np.maximum(p, 1e-12)) + f * x / KT) * hc; wt += hc
    G = acc / np.maximum(wt, 1)
    D = _km_d(segs, conds, edges, x, sig * sig)
    return _quad_mfpt(x, G - target * x / KT, D, a, b)


# ------------------------------------------------------------------ exact likelihood, one structure removed
def _ref_variant(segs, conds, target, a, b, kind):
    import estimate as O        # the reference (solution/estimate.py, or oracle_core in a control directory)

    class Variant(O.Model):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            if kind == "const_d":                                # one coefficient: D constant in x
                self.BD = np.ones((self.n - 1, 1)); self.nD = 1
                self.tD = None

        def value_grad(self, th):
            v, g = super().value_grad(th)
            if kind == "no_noise":
                g = g.copy(); g[-1] = 0.0                        # sigma held at its starting value
            return v, g

        def stats_grad(self, th, props, stats, want_value=False):
            v, g = super().stats_grad(th, props, stats, want_value)
            if kind == "no_noise":
                g = g.copy(); g[-1] = 0.0
            return v, g

        def mfpt(self, th, force, a_, b_, nq=20001):
            if kind != "const_d":
                return super().mfpt(th, force, a_, b_, nq)
            from scipy.interpolate import BSpline
            c, d, _ = self.split(th)
            xq = np.linspace(self.lo, self.hi, nq)
            U = BSpline(self.tG, c, 3)(xq) - force * xq / KT
            return _quad_mfpt(xq, U, np.full(nq, math.exp(d[0])), a_, b_)

    def initial(model, segs_, conds_):
        th = O.initial(O.Model(segs_[:1], conds_[:1], model.lo, model.hi), segs_, conds_)
        nG = model.nG
        th = np.concatenate([th[:nG], th[nG:nG + model.nD] if kind != "const_d" else th[nG:nG + 1], th[-1:]])
        if kind == "no_noise":
            th[-1] = math.log(0.05)
        return th

    allY = np.concatenate(segs)
    lo = float(np.quantile(allY, 0.0005)) - 1.0; hi = float(np.quantile(allY, 0.9995)) + 1.0
    sub = [y[: max(2000, len(y) // 4)] for y in segs]
    m1 = Variant(sub, conds, lo, hi)
    th = initial(m1, segs, conds)
    th = O.run_em(m1, th, 40, O.T0 + 0.35 * O.TIME_BUDGET, tol=0.2)
    m2 = Variant(segs, conds, lo, hi)
    th = O.run_em(m2, th, 40, O.T0 + 0.85 * O.TIME_BUDGET, tol=0.5)
    return m2.mfpt(th, target, a, b)


def const_d(segs, conds, target, a, b):
    return _ref_variant(segs, conds, target, a, b, "const_d")


def no_noise(segs, conds, target, a, b):
    return _ref_variant(segs, conds, target, a, b, "no_noise")


METHODS = {"dwell_bell": dwell_bell, "dwell_dhs": dwell_dhs, "dwell_quad": dwell_quad, "hist_km": hist_km,
           "km_deconv": km_deconv, "const_d": const_d, "no_noise": no_noise}
