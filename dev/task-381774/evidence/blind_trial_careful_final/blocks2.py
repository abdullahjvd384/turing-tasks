"""Block log-variance estimation, bootstrap of its error structure, and
band-limited Whittle fit of the fOU block-average spectrum."""
import math
import numpy as np
import numba as nb
from scipy.optimize import minimize
from scipy.special import gammaln
from estimate_core import _fit_day, _ll_block


@nb.njit(cache=False)
def _blocks_day(r, w, jm, iv, om2, B, big, out):
    n = r.shape[0]
    L = n // B
    gr = 0.6180339887498949
    x0 = math.log(iv)
    for b in range(B):
        rr = r[b * L:(b + 1) * L]
        ww = w[b * L:(b + 1) * L]
        jj = jm[b * L:(b + 1) * L]
        a = x0 - 6.0
        c = x0 + 4.0
        ng = 21
        best = -1e300
        bi = 0
        for k in range(ng):
            x = a + (c - a) * k / (ng - 1)
            f = _ll_block(rr, ww, jj, math.exp(x), om2, big)
            if f > best:
                best = f
                bi = k
        st = (c - a) / (ng - 1)
        lo = a + (bi - 1) * st
        hi = a + (bi + 1) * st
        x1 = hi - gr * (hi - lo)
        x2 = lo + gr * (hi - lo)
        f1 = _ll_block(rr, ww, jj, math.exp(x1), om2, big)
        f2 = _ll_block(rr, ww, jj, math.exp(x2), om2, big)
        for it in range(36):
            if f1 > f2:
                hi = x2
                x2 = x1
                f2 = f1
                x1 = hi - gr * (hi - lo)
                f1 = _ll_block(rr, ww, jj, math.exp(x1), om2, big)
            else:
                lo = x1
                x1 = x2
                f1 = f2
                x2 = lo + gr * (hi - lo)
                f2 = _ll_block(rr, ww, jj, math.exp(x2), om2, big)
        out[b] = 0.5 * (lo + hi)


@nb.njit(cache=False)
def block_logvar(R, w, iv, th, J, B, big):
    nd = R.shape[0]
    out = np.empty((nd, B))
    tmp = np.empty(B)
    for d in range(nd):
        _blocks_day(R[d], w, J[d], iv[d], th[d] * iv[d], B, big, tmp)
        out[d, :] = tmp
    return out


@nb.njit(cache=False)
def boot_block_errors(w, iv, th, J, B, nrep, big, seed):
    """Simulate each day under constant level IV_d (seasonal shape w) + MA(1)
    noise; re-run the full estimation (daily theta, then blocks); return the
    mean error vector (B) and second-moment matrix (B,B) of log block levels."""
    np.random.seed(seed)
    nd = iv.shape[0]
    n = w.shape[0]
    r = np.empty(n)
    sw = np.sqrt(w)
    s1 = np.zeros(B)
    s2 = np.zeros((B, B))
    tmp = np.empty(B)
    cnt = 0
    for d in range(nd):
        om = math.sqrt(th[d] * iv[d])
        siv = math.sqrt(iv[d])
        for k in range(nrep):
            eprev = om * np.random.randn()
            for i in range(n):
                e = om * np.random.randn()
                r[i] = siv * sw[i] * np.random.randn() + e - eprev
                eprev = e
            ivb, thb = _fit_day(r, w, J[d], big)
            _blocks_day(r, w, J[d], ivb, thb * ivb, B, big, tmp)
            for a in range(B):
                ea = tmp[a] - math.log(iv[d])
                s1[a] += ea
                for b in range(B):
                    s2[a, b] += ea * (tmp[b] - math.log(iv[d]))
            cnt += 1
    s1 /= cnt
    s2 /= cnt
    return s1, s2


def error_autocov(m1, m2):
    """Average autocovariance (lags 0..B-1) of the flattened block-error series."""
    B = len(m1)
    C = m2 - np.outer(m1, m1)
    ce = np.array([np.sum(np.diag(C, k)) / B for k in range(B)])
    return ce


def err_spectrum(ce, lams):
    f = ce[0] + 2 * sum(ce[k] * np.cos(k * lams) for k in range(1, len(ce)))
    return f / (2 * np.pi)


class BlockSpec:
    def __init__(self, lams, B, M=12):
        self.delta = 1.0 / B
        ms = np.arange(-M, M + 1)
        x = lams[:, None] + 2 * np.pi * ms[None, :]
        self.lom = np.log(np.abs(x) / self.delta)
        self.om2 = (np.abs(x) / self.delta) ** 2
        s = np.sin(x / 2) / (x / 2)
        self.S2 = s ** 2 / self.delta

    def f(self, H, eta2, kappa):
        CH = math.exp(gammaln(2 * H + 1)) * math.sin(math.pi * H) / (2 * math.pi)
        fy = np.exp((1 - 2 * H) * self.lom) / (kappa ** 2 + self.om2)
        return 4.0 * eta2 * CH * (fy * self.S2).sum(1)


def binned_periodogram(x, lam_lo, nbin_hi=4):
    N = len(x)
    x = x - x.mean()
    I = np.abs(np.fft.rfft(x)) ** 2 / (2 * np.pi * N)
    k = np.arange(len(I))
    lam = 2 * np.pi * k / N
    sel = (lam >= lam_lo) & (k > 0) & (k < (N + 1) // 2)
    lam, I = lam[sel], I[sel]
    # bin: keep single ordinates at low frequency, pool by nbin above 2x lam_lo
    nb_ = len(lam) // nbin_hi
    lam_b = lam[:nb_ * nbin_hi].reshape(nb_, nbin_hi).mean(1)
    I_b = I[:nb_ * nbin_hi].reshape(nb_, nbin_hi).mean(1)
    cnt = np.full(nb_, float(nbin_hi))
    return lam_b, I_b, cnt


def whittle(x, B, ce, pmax_days=7.0, kappa_fixed=None, nug_free=False,
            nbin=4, M=12, kappa_max=50.0):
    lam, I, cnt = binned_periodogram(x, 2 * np.pi / (pmax_days * B), nbin)
    sm = BlockSpec(lam, B, M)
    fe = err_spectrum(ce, lam)

    def unpack(p):
        H = 1 / (1 + math.exp(-p[0]))
        eta2 = math.exp(p[1])
        kappa = kappa_fixed if kappa_fixed is not None else min(math.exp(p[2]), kappa_max)
        sc = math.exp(p[-1]) if nug_free else 1.0
        return H, eta2, kappa, sc

    def obj(p):
        H, eta2, kappa, sc = unpack(p)
        if not (1e-3 < H < 0.999):
            return 1e10
        f = sm.f(H, eta2, kappa) + sc * fe
        return np.sum(cnt * (np.log(f) + I / f)) / cnt.sum()

    best = None
    starts = []
    for H0 in (0.05, 0.15, 0.3, 0.5, 0.75):
        for k0 in ((0.02, 1.0) if kappa_fixed is None else (kappa_fixed,)):
            starts.append((H0, k0))
    for H0, k0 in starts:
        f1 = sm.f(H0, 1.0, k0)
        e0 = max(np.mean(I - fe), 0.1 * np.mean(I)) / np.mean(f1)
        p0 = [math.log(H0 / (1 - H0)), math.log(e0)]
        if kappa_fixed is None:
            p0.append(math.log(k0))
        if nug_free:
            p0.append(0.0)
        r = minimize(obj, np.array(p0), method="Nelder-Mead",
                     options=dict(maxiter=2000, xatol=1e-5, fatol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    r = minimize(obj, best.x, method="Nelder-Mead",
                 options=dict(maxiter=3000, xatol=1e-7, fatol=1e-12))
    if r.fun < best.fun:
        best = r
    return unpack(best.x), best.fun
