"""Prototype reference: exact grid-HMM likelihood (finite-volume CTMC propagator over dt, Gaussian noise),
B-spline G0 and ln D, analytic gradient (forward-backward + Frechet adjoint of expm), L-BFGS."""
import math
import time
import numpy as np
import numba as nb
from scipy.interpolate import BSpline
from scipy.linalg import expm_frechet, expm
from scipy.optimize import minimize
import fbfast

KT = 4.11


def bspline_basis(x, lo, hi, nb_, k=3):
    inner = np.linspace(lo, hi, nb_ - k + 1)
    t = np.concatenate([[lo] * k, inner, [hi] * k])
    B = BSpline.design_matrix(np.clip(x, lo, hi), t, k).toarray()
    return B, t


@nb.njit(parallel=True, cache=False)
def fb_all(ys, starts, lens, x, sig, P_all, pi_all, w, tidx):
    """Forward-backward for every trajectory. Returns loglik per traj, counts N (per traj, n x n),
    sum_k gamma_k(i) (y-x_i)^2 per traj (for sigma), gamma_0 per traj."""
    T = len(starts)
    n = len(x)
    ll = np.zeros(T)
    Nc = np.zeros((T, n, n))
    s2 = np.zeros(T)
    g0 = np.zeros((T, n))
    for t in nb.prange(T):
        P = P_all[tidx[t]]
        pi = pi_all[tidx[t]]
        K = lens[t]
        y = ys[starts[t]:starts[t] + K]
        A = np.zeros((K, n))
        E = np.zeros((K, n))
        c = np.zeros(K)
        norm = 1.0 / (math.sqrt(2 * math.pi) * sig)
        for k in range(K):
            for i in range(n):
                d = (y[k] - x[i]) / sig
                E[k, i] = norm * math.exp(-0.5 * d * d)
        tot = 0.0
        for i in range(n):
            A[0, i] = pi[i] * E[0, i]
            tot += A[0, i]
        c[0] = tot
        for i in range(n):
            A[0, i] /= tot
        for k in range(1, K):
            tot = 0.0
            for j in range(n):
                lo = max(0, j - w)
                hi = min(n, j + w + 1)
                acc = 0.0
                for i in range(lo, hi):
                    acc += A[k - 1, i] * P[i, j]
                v = acc * E[k, j]
                A[k, j] = v
                tot += v
            c[k] = tot
            for j in range(n):
                A[k, j] /= tot
        l = 0.0
        for k in range(K):
            l += math.log(c[k])
        ll[t] = l
        b = np.ones(n)
        bn = np.zeros(n)
        ss = 0.0
        for i in range(n):
            gm = A[K - 1, i]
            d = y[K - 1] - x[i]
            ss += gm * d * d
        for k in range(K - 1, 0, -1):
            # bn(i) = sum_j P_ij E_k(j) b(j) / c_k ; counts
            eb = np.empty(n)
            for j in range(n):
                eb[j] = E[k, j] * b[j] / c[k]
            for i in range(n):
                lo = max(0, i - w)
                hi = min(n, i + w + 1)
                acc = 0.0
                ai = A[k - 1, i]
                for j in range(lo, hi):
                    v = P[i, j] * eb[j]
                    acc += v
                    Nc[t, i, j] += ai * v
                bn[i] = acc
            for i in range(n):
                b[i] = bn[i]
            for i in range(n):
                gm = A[k - 1, i] * b[i]
                d = y[k - 1] - x[i]
                ss += gm * d * d
                if k == 1:
                    g0[t, i] = gm
        s2[t] = ss
    return ll, Nc, s2, g0


class Model:
    def __init__(self, trajs, forces, dt, h=0.33, nG=None, nD=7, lamG=2.0, lamD=2.0):
        allY = np.concatenate(trajs)
        lo = np.quantile(allY, 0.0005) - 1.0
        hi = np.quantile(allY, 0.9995) + 1.0
        n = int(round((hi - lo) / h))
        self.h = (hi - lo) / n
        self.edges = lo + self.h * np.arange(n + 1)
        self.x = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.n = n
        self.lo, self.hi = lo, hi
        nG = nG or int(round((hi - lo) / 1.5)) + 3
        self.BG, self.tG = bspline_basis(self.x, lo, hi, nG)
        self.BD, self.tD = bspline_basis(self.edges[1:-1], lo, hi, nD)
        self.nG, self.nD = nG, nD
        self.forces = np.asarray(forces, float)
        self.dt = dt
        self.ys = allY.astype(np.float64)
        self.lens = np.array([len(t) for t in trajs], np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.lens)[:-1]]).astype(np.int64)
        self.tidx = np.arange(len(trajs), dtype=np.int64)
        self.lamG, self.lamD = lamG, lamD
        self.Ntot = len(allY)

    def unpack(self, th):
        return th[:self.nG], th[self.nG:self.nG + self.nD], th[-1]

    def build(self, th):
        c, d, ls = self.unpack(th)
        G = self.BG @ c
        lnD = self.BD @ d
        return G, lnD, math.exp(ls)

    def value_grad(self, th):
        c, d, ls = self.unpack(th)
        sig = math.exp(ls)
        G = self.BG @ c
        lnDh = self.BD @ d
        a = np.exp(lnDh) / self.h ** 2
        n = self.n
        Ps, pis, Qs, ups, dns = [], [], [], [], []
        for f in self.forces:
            U = G - f * self.x / KT
            dU = np.diff(U)
            up = a * np.exp(-dU / 2)
            dn = a * np.exp(dU / 2)
            Q = np.zeros((n, n))
            i = np.arange(n - 1)
            Q[i, i + 1] = up
            Q[i + 1, i] = dn
            Q[np.arange(n), np.arange(n)] = -Q.sum(1)
            P = expm(Q * self.dt)
            P = np.maximum(P, 1e-300)
            pi = np.exp(-(U - U.min()))
            pi /= pi.sum()
            Ps.append(P); pis.append(pi); Qs.append(Q); ups.append(up); dns.append(dn)
        P_all = np.array(Ps)
        # band width
        w = 1
        for P in Ps:
            idx = np.argwhere(P > 1e-14)
            w = max(w, int(np.abs(idx[:, 0] - idx[:, 1]).max()))
        w = min(w, n)
        ll, Nc, s2, g0 = fbfast.fb_all(self.ys, self.starts, self.lens, self.x, sig, P_all, np.array(pis), w, self.tidx)
        L = ll.sum()
        gG = np.zeros(n)
        gD = np.zeros(n - 1)
        for t, f in enumerate(self.forces):
            P, Q, up, dn = Ps[t], Qs[t], ups[t], dns[t]
            Gm = Nc[t] / P
            _, M = expm_frechet(Q.T * self.dt, Gm, compute_expm=True)
            M = M * self.dt
            i = np.arange(n - 1)
            dup = M[i, i + 1] - M[i, i]
            ddn = M[i + 1, i] - M[i + 1, i + 1]
            gD += dup * up + ddn * dn
            gU = np.zeros(n)
            gU[i + 1] += -0.5 * dup * up + 0.5 * ddn * dn
            gU[i] += 0.5 * dup * up - 0.5 * ddn * dn
            gU += -g0[t] + pis[t]
            gG += gU
        gls = (s2.sum() / sig ** 2 - self.Ntot)
        gc = self.BG.T @ gG
        gd = self.BD.T @ gD
        # penalties (second differences)
        pen = 0.0
        D2 = np.diff(c, 2); pen += self.lamG * (D2 ** 2).sum()
        gpc = np.zeros_like(c)
        gpc[:-2] += 2 * self.lamG * D2; gpc[1:-1] += -4 * self.lamG * D2; gpc[2:] += 2 * self.lamG * D2
        E2 = np.diff(d, 2); pen += self.lamD * (E2 ** 2).sum()
        gpd = np.zeros_like(d)
        gpd[:-2] += 2 * self.lamD * E2; gpd[1:-1] += -4 * self.lamD * E2; gpd[2:] += 2 * self.lamD * E2
        val = -(L - pen)
        grad = -np.concatenate([gc - gpc, gd - gpd, [gls]])
        return val, grad

    def init(self, trajs):
        # G0 from tilted histograms (noise ignored), averaged
        acc = np.zeros(self.n); wt = np.zeros(self.n)
        for y, f in zip(trajs, self.forces):
            hcount, _ = np.histogram(y, bins=self.edges)
            hs = np.convolve(hcount, np.ones(5) / 5, mode="same") + 0.5
            U = -np.log(hs / hs.sum())
            acc += (U + f * self.x / KT) * hcount
            wt += hcount
        G = np.where(wt > 0, acc / np.maximum(wt, 1), np.nan)
        good = wt > 20
        G = np.interp(self.x, self.x[good], G[good])
        # walls outside the populated range
        xl, xr = self.x[good][0], self.x[good][-1]
        G = G + 2.0 * np.clip(xl - self.x, 0, None) ** 2 + 2.0 * np.clip(self.x - xr, 0, None) ** 2
        c = np.linalg.lstsq(self.BG, G - G.min(), rcond=None)[0]
        d = np.full(self.nD, math.log(10.0))
        dy = np.concatenate([np.diff(y) for y in trajs])
        sig0 = 0.7 * math.sqrt(np.median(dy ** 2) / 2)
        return np.concatenate([c, d, [math.log(max(sig0, 0.2))]])

    def mfpt(self, th, force, a, b, nq=20001):
        c, d, ls = self.unpack(th)
        xq = np.linspace(self.lo, self.hi, nq)
        BGq = BSpline(self.tG, c, 3)(xq)
        lnDq = BSpline(self.tD, d, 3)(np.clip(xq, self.lo, self.hi))
        U = BGq - force * xq / KT
        m = U.min()
        wq = np.exp(-(U - m))
        cw = np.concatenate([[0.0], np.cumsum(0.5 * (wq[1:] + wq[:-1]) * (xq[1] - xq[0]))])
        sel = (xq >= a) & (xq <= b)
        gs = np.exp(U[sel] - m - lnDq[sel])
        Tab = np.trapz(gs * cw[sel], xq[sel])
        Tba = np.trapz(gs * (cw[-1] - cw[sel]), xq[sel])
        return Tab, Tba


def fit(trajs, forces, dt, maxiter=300, verbose=True, **kw):
    m = Model(trajs, forces, dt, **kw)
    th0 = m.init(trajs)
    t0 = time.time()
    it = [0]

    def cb(th):
        it[0] += 1
        if verbose and it[0] % 10 == 0:
            v, _ = m.value_grad(th)
            print(f"  it {it[0]} f={v:.2f} sig={math.exp(th[-1]):.3f} t={time.time()-t0:.0f}s", flush=True)

    r = minimize(m.value_grad, th0, jac=True, method="L-BFGS-B", callback=cb,
                 options=dict(maxiter=maxiter, maxcor=20, ftol=1e-11, gtol=1e-5))
    if verbose:
        print(" done", r.message, r.nit, f"{time.time()-t0:.0f}s", flush=True)
    return m, r.x
