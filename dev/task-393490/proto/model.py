"""Prototype: constant-force trajectories of a 1D Smoluchowski diffusion with position-dependent D,
observed at interval dt with white Gaussian noise. Truth = MFPT at a target force by quadrature."""
import math
import numpy as np
import numba as nb
from scipy.interpolate import CubicSpline
from scipy.linalg import expm

KT = 4.11  # pN nm


def landscape(ctrl_x, ctrl_u, f_ref, wall_lo, wall_hi, wall_k=2.0):
    """G0(x) in kT: cubic spline through control points of U_ref (potential at f_ref), plus the tilt
    back to zero force, with quadratic walls beyond [wall_lo, wall_hi] (C1-continuous)."""
    cs = CubicSpline(ctrl_x, ctrl_u, bc_type="clamped")

    def U_ref(x):
        x = np.asarray(x, float)
        u = cs(np.clip(x, ctrl_x[0], ctrl_x[-1]))
        lo, hi = x < wall_lo, x > wall_hi
        u = np.where(lo, cs(wall_lo) + cs(wall_lo, 1) * (x - wall_lo) + wall_k * (x - wall_lo) ** 2, u)
        u = np.where(hi, cs(wall_hi) + cs(wall_hi, 1) * (x - wall_hi) + wall_k * (x - wall_hi) ** 2, u)
        return u

    return lambda x: U_ref(x) + f_ref * np.asarray(x, float) / KT


def logD_fn(base, bumps):
    """ln D(x) = ln base + sum a_i exp(-(x-c_i)^2/(2 w_i^2))."""
    def f(x):
        x = np.asarray(x, float)
        out = np.full_like(x, math.log(base))
        for a, c, w in bumps:
            out = out + a * np.exp(-(x - c) ** 2 / (2 * w * w))
        return out
    return f


def generator(U, D_half, h):
    """Reversible finite-volume CTMC generator on a uniform grid: U at cell centres (n), D at the
    n-1 interfaces. Stationary law prop. to exp(-U)."""
    n = len(U)
    Q = np.zeros((n, n))
    dU = np.diff(U)
    up = D_half / h ** 2 * np.exp(-dU / 2)
    dn = D_half / h ** 2 * np.exp(dU / 2)
    i = np.arange(n - 1)
    Q[i, i + 1] = up
    Q[i + 1, i] = dn
    Q[np.arange(n), np.arange(n)] = -Q.sum(1)
    return Q


@nb.njit(cache=False)
def _sample_chain(cum, x0, nstep, u):
    out = np.empty(nstep, np.int64)
    s = x0
    n = cum.shape[1]
    for k in range(nstep):
        out[k] = s
        r = u[k]
        lo, hi = 0, n - 1
        row = cum[s]
        while lo < hi:
            m = (lo + hi) // 2
            if row[m] < r:
                lo = m + 1
            else:
                hi = m
        s = lo
    return out


def simulate(G0, logD, force, dt, nobs, sigma, rng, xlo=-12.0, xhi=40.0, nfine=1600):
    """Exact (fine-grid CTMC) sampling at interval dt, stationary start, plus N(0, sigma^2) noise."""
    edges = np.linspace(xlo, xhi, nfine + 1)
    xc = 0.5 * (edges[1:] + edges[:-1])
    h = edges[1] - edges[0]
    U = G0(xc) - force * xc / KT
    Dh = np.exp(logD(edges[1:-1]))
    Q = generator(U, Dh, h)
    P = expm(Q * dt)
    P = np.clip(P, 0, None)
    P /= P.sum(1, keepdims=True)
    cum = np.cumsum(P, 1)
    cum[:, -1] = 1.0
    pi = np.exp(-(U - U.min()))
    pi /= pi.sum()
    x0 = int(np.searchsorted(np.cumsum(pi), rng.random()))
    idx = _sample_chain(cum, min(x0, nfine - 1), nobs, rng.random(nobs))
    x = xc[idx] + (rng.random(nobs) - 0.5) * h
    return x + sigma * rng.standard_normal(nobs), x


def mfpt(G0, logD, force, a, b, lo=-15.0, hi=45.0, n=200001):
    """Exact MFPTs a->b and b->a (a < b) of the diffusion with stationary law exp(-U), U = G0 - f x / kT,
    reflecting at lo/hi far in the walls: T_ab = int_a^b e^U/D int_lo^y e^-U, T_ba = int_a^b e^U/D int_y^hi e^-U."""
    x = np.linspace(lo, hi, n)
    U = G0(x) - force * x / KT
    m = U.min()
    w = np.exp(-np.minimum(U - m, 700.0))
    dx = x[1] - x[0]
    cw = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * dx)])   # int_lo^x e^{-(U-m)}
    tot = cw[-1]
    sel = (x >= a) & (x <= b)
    xs, cs = x[sel], cw[sel]
    gs = np.exp(U[sel] - m - logD(xs))                                  # e^{U-m}/D on [a, b]
    Tab = np.trapz(gs * cs, xs)
    Tba = np.trapz(gs * (tot - cs), xs)
    return Tab, Tba
