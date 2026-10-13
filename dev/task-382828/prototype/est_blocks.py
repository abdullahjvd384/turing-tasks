import numpy as np
from numba import njit
from scipy.optimize import minimize_scalar


@njit(cache=True)
def _block_ll(x, start, end, xi, nu, du):
    """sum over blocks of log int prod_j f(x_j/s)/s  d log s  (flat prior on log s)"""
    cc = 1.0 / xi + 1.0
    tot = 0.0
    lf = np.empty(nu)
    for b in range(start.size):
        s0 = start[b]; e0 = end[b]
        L = e0 - s0
        if L < 2:
            continue
        m = 0.0
        for j in range(s0, e0):
            m += np.log(x[j])
        m /= L
        mx = -1e300
        for iu in range(nu):
            u = m + (iu - nu // 2) * du
            eu = np.exp(-u)
            v = -L * u
            for j in range(s0, e0):
                v -= cc * np.log1p(xi * x[j] * eu)
            lf[iu] = v
            if v > mx:
                mx = v
        s = 0.0
        for iu in range(nu):
            s += np.exp(lf[iu] - mx)
        tot += mx + np.log(s * du)
    return tot


def block_scale_free(x, start, end):
    r = minimize_scalar(lambda v: -_block_ll(x, start, end, v, 121, 0.1), bounds=(1e-3, 0.8), method="bounded",
                        options={"xatol": 1e-5})
    return float(r.x)


def spells(hours):
    brk = np.flatnonzero(np.diff(hours) > 1) + 1
    start = np.concatenate([[0], brk]).astype(np.int64)
    end = np.concatenate([brk, [hours.size]]).astype(np.int64)
    return start, end


def pairs_within(hours):
    """disjoint consecutive-hour pairs inside spells"""
    start, end = spells(hours)
    s, e = [], []
    for a, b in zip(start, end):
        for j in range(a, b - 1, 2):
            s.append(j); e.append(j + 2)
    return np.array(s, dtype=np.int64), np.array(e, dtype=np.int64)
