"""Reference estimator for force-extrapolated-folding-kinetics (two folding / unfolding paths).

Model: the extension x of the molecule at constant force f lives on a graph: a common segment for x <= xl, a common
segment for x >= xr, and two parallel paths over (xl, xr). On the common segments the potential is
G0(x) - f x / kT, on path m it is Gm(x) - f x / kT with Gm = G0 at xl and xr; D(x) is the same on every segment.
Observed every interval with white Gaussian noise of SD sigma. Method: exact likelihood through the reversible
finite-volume chain on the graph (0.33-nm cells; the two paths share cell centres), its propagator expm(Q dt) per
(force, interval), and a windowed forward-backward pass over the states sorted by extension. G0 is a cubic B-spline
(knots 0.75 nm), each path adds a cubic B-spline deviation on [xl, xr] with zero end coefficients (continuity at the
junctions), ln D a cubic B-spline (14 functions); light roughness penalties. Exact gradient (expected transition
counts -> adjoint Frechet derivative of expm -> generator -> coefficients). Fit: both paths from a symmetry-breaking
start on a quarter of every trajectory (EM with SQUAREM; M-step by L-BFGS on the expected complete-data
log-likelihood), then on all data a few EM cycles and L-BFGS on the exact penalised log-likelihood to convergence or
the deadline. The MFPTs at the target force come from the fitted functions on a fine graph (0.05-nm cells) by exact linear solves.
"""
import argparse
import json
import math
import os
import time

# small (about 150 x 150) matrices: multi-threaded BLAS only contends with the Numba threads; use one BLAS thread
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numba as nb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spl  # noqa: E402
from scipy.interpolate import BSpline  # noqa: E402
from scipy.linalg import expm, expm_frechet  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

KT = 4.11            # pN nm
H = 0.33             # grid cell (nm)
H_FINE = 0.05        # cell of the graph used for the final MFPTs (nm)
NSD = 5.5            # emission window (noise SDs)
T0 = time.time()
TIME_BUDGET = 960.0  # s for the whole run (checked after every M-step iteration)


# ----------------------------------------------------------------------------------------------- graph
def build_graph(lo, hi, h, xl, xr):
    """States sorted by extension: one cell per centre outside (xl, xr), one per path inside. Returns x positions,
    labels (0 common, 1, 2), edge endpoints (i, j) and edge interface positions."""
    n = int(round((hi - lo) / h))
    h = (hi - lo) / n
    xc = lo + h * (np.arange(n) + 0.5)
    xs, lab, idx = [], [], {}
    for k, x in enumerate(xc):
        for m in ((1, 2) if xl < x < xr else (0,)):
            idx[(k, m)] = len(xs); xs.append(x); lab.append(m)
    ei, ej, xe = [], [], []
    for k in range(n - 1):
        ma = (1, 2) if xl < xc[k] < xr else (0,)
        mb = (1, 2) if xl < xc[k + 1] < xr else (0,)
        pairs = [(a, b) for a in ma for b in mb if a == b or a == 0 or b == 0]
        for a, b in pairs:
            ei.append(idx[(k, a)]); ej.append(idx[(k + 1, b)]); xe.append(0.5 * (xc[k] + xc[k + 1]))
    return np.array(xs), np.array(lab), np.array(ei), np.array(ej), np.array(xe), h


def bspline(x, lo, hi, nb_, k=3):
    t = np.concatenate([[lo] * k, np.linspace(lo, hi, nb_ - k + 1), [hi] * k])
    return BSpline.design_matrix(np.clip(x, lo, hi), t, k).toarray(), t


# ----------------------------------------------------------------------------------------------- forward-backward
@nb.njit(cache=False, fastmath=True)
def fb_one(y, xs, sig, P, PT, pi, lob, hib, nsd):
    """Forward-backward over states sorted by x; emission window = states with |x - y| <= nsd sig; propagator
    support of row i is [lob[i], hib[i]). Returns loglik, expected transition counts, sum gamma (y-x)^2, gamma_0."""
    n = len(xs); K = len(y)
    lo_k = np.empty(K, np.int64); hi_k = np.empty(K, np.int64)
    half = nsd * sig
    for k in range(K):
        lo_k[k] = np.searchsorted(xs, y[k] - half)
        hi_k[k] = np.searchsorted(xs, y[k] + half)
        if hi_k[k] <= lo_k[k]:                      # observation beyond the grid: nearest states
            if lo_k[k] >= n:
                lo_k[k] = n - 1; hi_k[k] = n
            else:
                hi_k[k] = lo_k[k] + 1
    W = 0
    for k in range(K):
        W = max(W, hi_k[k] - lo_k[k])
    A = np.zeros((K, W)); E = np.zeros((K, W)); cc = np.zeros(K)
    norm = 1.0 / (math.sqrt(2 * math.pi) * sig)
    inv = 1.0 / sig
    for k in range(K):
        for j in range(lo_k[k], hi_k[k]):
            d = (y[k] - xs[j]) * inv
            E[k, j - lo_k[k]] = norm * math.exp(-0.5 * d * d)
    tot = 0.0
    for j in range(lo_k[0], hi_k[0]):
        v = pi[j] * E[0, j - lo_k[0]]; A[0, j - lo_k[0]] = v; tot += v
    if tot <= 0.0:
        tot = 1e-300
    cc[0] = tot
    for j in range(hi_k[0] - lo_k[0]):
        A[0, j] /= tot
    for k in range(1, K):
        l0 = lo_k[k - 1]; h0 = hi_k[k - 1]; l1 = lo_k[k]; h1 = hi_k[k]
        tot = 0.0
        for j in range(l1, h1):
            a = max(l0, lob[j]); b = min(h0, hib[j])
            acc = 0.0
            for i in range(a, b):
                acc += A[k - 1, i - l0] * PT[j, i]
            v = acc * E[k, j - l1]
            A[k, j - l1] = v; tot += v
        if tot <= 0.0:
            tot = 1e-300
        cc[k] = tot
        for j in range(h1 - l1):
            A[k, j] /= tot
    ll = 0.0
    for k in range(K):
        ll += math.log(cc[k])
    N = np.zeros((n, n))
    s2 = 0.0
    g0 = np.zeros(n)
    b = np.ones(W); bn = np.zeros(W); eb = np.zeros(W)
    for j in range(lo_k[K - 1], hi_k[K - 1]):
        d = y[K - 1] - xs[j]; s2 += A[K - 1, j - lo_k[K - 1]] * d * d
    if K == 1:
        for j in range(lo_k[0], hi_k[0]):
            g0[j] = A[0, j - lo_k[0]]
    for k in range(K - 1, 0, -1):
        l0 = lo_k[k - 1]; h0 = hi_k[k - 1]; l1 = lo_k[k]; h1 = hi_k[k]
        ic = 1.0 / cc[k]
        for j in range(l1, h1):
            eb[j - l1] = E[k, j - l1] * b[j - l1] * ic
        for i in range(l0, h0):
            a = max(l1, lob[i]); bb = min(h1, hib[i])
            acc = 0.0
            ai = A[k - 1, i - l0]
            for j in range(a, bb):
                v = P[i, j] * eb[j - l1]
                acc += v
                N[i, j] += ai * v
            bn[i - l0] = acc
        for i in range(h0 - l0):
            b[i] = bn[i]
        for i in range(l0, h0):
            gm = A[k - 1, i - l0] * b[i - l0]
            d = y[k - 1] - xs[i]
            s2 += gm * d * d
            if k == 1:
                g0[i] = gm
    return ll, N, s2, g0


@nb.njit(parallel=True, cache=False)
def fb_all(ys, starts, lens, xs, sig, P_all, PT_all, pi_all, lob_all, hib_all, tidx, nsd):
    T = len(starts); n = len(xs)
    ll = np.zeros(T); Nc = np.zeros((T, n, n)); s2 = np.zeros(T); g0 = np.zeros((T, n))
    for t in nb.prange(T):
        q = tidx[t]
        l, N, s, g = fb_one(ys[starts[t]:starts[t] + lens[t]], xs, sig, P_all[q], PT_all[q], pi_all[q],
                            lob_all[q], hib_all[q], nsd)
        ll[t] = l; Nc[t] = N; s2[t] = s; g0[t] = g
    return ll, Nc, s2, g0


# ----------------------------------------------------------------------------------------------- model
class Model:
    def __init__(self, segs, conds, lo, hi, xl, xr, lamG=0.05, lamP=0.05, lamD=0.5, nD=14):
        self.lo, self.hi, self.xl, self.xr = lo, hi, xl, xr
        self.xs, self.lab, self.ei, self.ej, self.xe, self.h = build_graph(lo, hi, H, xl, xr)
        self.n = len(self.xs)
        self.nG = int(round((hi - lo) / 0.75)) + 3
        self.nP = max(5, int(round((xr - xl) / 0.75)) + 3)
        self.nD = nD
        self.BG, self.tG = bspline(self.xs, lo, hi, self.nG)
        Bp, self.tP = bspline(self.xs, xl, xr, self.nP)
        inside = (self.xs > xl) & (self.xs < xr)
        self.B1 = Bp * ((self.lab == 1) & inside)[:, None]
        self.B2 = Bp * ((self.lab == 2) & inside)[:, None]
        self.free = np.arange(1, self.nP - 1)                       # end coefficients fixed at 0
        self.BD, self.tD = bspline(self.xe, lo, hi, nD)
        keys = sorted(set(conds))
        self.keys = keys
        self.tidx = np.array([keys.index(c) for c in conds], np.int64)
        self.ys = np.concatenate(segs).astype(np.float64)
        self.lens = np.array([len(s) for s in segs], np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.lens)[:-1]]).astype(np.int64)
        self.Ntot = len(self.ys)
        self.lamG, self.lamP, self.lamD = lamG, lamP, lamD
        nf = len(self.free)
        self.sizes = (self.nG, nf, nf, nD, 1)

    def split(self, th):
        a = np.cumsum((0,) + self.sizes)
        c, p1, p2, d, ls = (th[a[i]:a[i + 1]] for i in range(5))
        return c, p1, p2, d, ls[0]

    def full(self, p):
        q = np.zeros(self.nP); q[self.free] = p
        return q

    def potential(self, th):
        c, p1, p2, d, _ = self.split(th)
        return self.BG @ c + self.B1 @ self.full(p1) + self.B2 @ self.full(p2)

    def propagators(self, th):
        c, p1, p2, d, ls = self.split(th)
        G = self.potential(th)
        a = np.exp(self.BD @ d) / self.h ** 2
        n = self.n; ei, ej = self.ei, self.ej
        out = []
        for f, dt in self.keys:
            U = G - f * self.xs / KT
            dU = U[ej] - U[ei]
            up = a * np.exp(-dU / 2); dn = a * np.exp(dU / 2)
            Q = np.zeros((n, n))
            Q[ei, ej] = up; Q[ej, ei] = dn
            Q[np.arange(n), np.arange(n)] = -Q.sum(1)
            pi = np.exp(-(U - U.min())); pi /= pi.sum()
            out.append((Q, up, dn, dt, pi))
        return out

    def estep(self, th, props=None):
        props = props or self.propagators(th)
        sig = math.exp(self.split(th)[4])
        Ps, PTs, lobs, hibs = [], [], [], []
        for Q, _, _, dt, _ in props:
            P = np.maximum(expm(Q * dt), 1e-300)
            sup = (P > 1e-14) | (P.T > 1e-14)                             # symmetric support
            lob = np.argmax(sup, axis=0).astype(np.int64)                 # rows i with P[i, j] > tol, per column j
            hib = (self.n - np.argmax(sup[::-1, :], axis=0)).astype(np.int64)
            Ps.append(P); PTs.append(np.ascontiguousarray(P.T)); lobs.append(lob); hibs.append(hib)
        # [lob[s], hib[s]) holds every state linked to s in either direction (forward: rows of column s; backward:
        # columns of row s)
        ll, Nc, s2, g0 = fb_all(self.ys, self.starts, self.lens, self.xs, sig, np.array(Ps), np.array(PTs),
                                np.array([p[4] for p in props]), np.array(lobs), np.array(hibs), self.tidx, NSD)
        stats = []
        for q in range(len(props)):
            sel = self.tidx == q
            stats.append((Nc[sel].sum(0), g0[sel].sum(0), int(sel.sum())))
        return float(ll.sum()), (stats, float(s2.sum()))

    def penalty(self, th):
        c, p1, p2, d, _ = self.split(th)
        pen = 0.0; grads = []
        for v, lam in ((c, self.lamG), (p1, self.lamP), (p2, self.lamP), (d, self.lamD)):
            D2 = np.diff(v, 2)
            pen += lam * (D2 ** 2).sum()
            g = np.zeros_like(v)
            if len(v) >= 3:
                g[:-2] += D2; g[1:-1] -= 2 * D2; g[2:] += D2
            grads.append(2 * lam * g)
        return pen, grads

    def stats_grad(self, th, props, stats, want_value=False):
        sts, s2 = stats
        ls = self.split(th)[4]
        sig = math.exp(ls)
        n = self.n; ei, ej = self.ei, self.ej
        gU = np.zeros(n); gD = np.zeros(len(ei))
        val = 0.0
        for (Q, up, dn, dt, pi), (N, g0, cnt) in zip(props, sts):
            P = np.maximum(expm(Q * dt), 1e-300)
            if want_value:
                nz = N > 0
                val += float((N[nz] * np.log(P[nz])).sum() + (g0 * np.log(np.maximum(pi, 1e-300))).sum())
            _, M = expm_frechet(Q.T * dt, N / P, compute_expm=True)
            M *= dt
            dup = (M[ei, ej] - M[ei, ei]) * up
            ddn = (M[ej, ei] - M[ej, ej]) * dn
            gD += dup + ddn
            np.add.at(gU, ej, -0.5 * dup + 0.5 * ddn)
            np.add.at(gU, ei, 0.5 * dup - 0.5 * ddn)
            gU += -g0 + cnt * pi
        pen, (gpc, gp1, gp2, gpd) = self.penalty(th)
        val += -self.Ntot * (ls + 0.5 * math.log(2 * math.pi)) - s2 / (2 * sig ** 2) - pen
        grad = np.concatenate([self.BG.T @ gU - gpc, (self.B1.T @ gU)[self.free] - gp1, (self.B2.T @ gU)[self.free] - gp2,
                               self.BD.T @ gD - gpd, [s2 / sig ** 2 - self.Ntot]])
        return val, grad

    def value_grad(self, th):
        props = self.propagators(th)
        ll, stats = self.estep(th, props)
        _, g = self.stats_grad(th, props, stats)
        return -(ll - self.penalty(th)[0]), -g

    def mfpt(self, th, force, a, b, h=H_FINE):
        """MFPTs a -> b and b -> a of the fitted model on a fine graph (exact sparse linear solves)."""
        c, p1, p2, d, _ = self.split(th)
        xs, lab, ei, ej, xe, h = build_graph(self.lo, self.hi, h, self.xl, self.xr)
        G = BSpline(self.tG, c, 3)(np.clip(xs, self.lo, self.hi))
        inside = (xs > self.xl) & (xs < self.xr)
        for m, p in ((1, p1), (2, p2)):
            dev = BSpline(self.tP, self.full(p), 3)(np.clip(xs, self.xl, self.xr))
            G = G + np.where((lab == m) & inside, dev, 0.0)
        U = G - force * xs / KT
        aD = np.exp(BSpline(self.tD, d, 3)(np.clip(xe, self.lo, self.hi))) / h ** 2
        dU = U[ej] - U[ei]
        N = len(xs)
        Q = sp.coo_matrix((np.concatenate([aD * np.exp(-dU / 2), aD * np.exp(dU / 2)]),
                           (np.concatenate([ei, ej]), np.concatenate([ej, ei]))), shape=(N, N)).tocsr()
        Q = (Q - sp.diags(np.asarray(Q.sum(1)).ravel())).tocsc()
        common = lab == 0
        ia = int(np.argmin(np.where(common, abs(xs - a), np.inf)))
        ib = int(np.argmin(np.where(common, abs(xs - b), np.inf)))
        out = []
        for s, t in ((ia, ib), (ib, ia)):
            keep = np.delete(np.arange(N), t)
            T = spl.spsolve(Q[keep][:, keep].tocsc(), -np.ones(N - 1))
            out.append(float(T[s if s < t else s - 1]))
        return out[0], out[1]


# ----------------------------------------------------------------------------------------------- fitting
def em_step(model, th, inner=60, deadline=float("inf")):
    props = model.propagators(th)
    ll, stats = model.estep(th, props)
    obj = ll - model.penalty(th)[0]

    def f(x):
        v, g = model.stats_grad(x, model.propagators(x), stats, want_value=True)
        return -v, -g
    last = {"x": th}

    def cb(xk):
        last["x"] = xk.copy()
        if time.time() > deadline:
            raise StopIteration
    try:
        new = minimize(f, th, jac=True, method="L-BFGS-B", callback=cb, options=dict(maxiter=inner, maxcor=20)).x
    except StopIteration:
        new = last["x"]
    return new, obj


def pen_loglik(model, th):
    ll, _ = model.estep(th)
    return ll - model.penalty(th)[0]


def run_em(model, th, cycles, deadline, tol=0.5, log=None):
    """EM accelerated by SQUAREM (scheme S3); stops when a cycle gains less than tol or at the deadline."""
    prev = -np.inf
    obj0 = -np.inf
    for cyc in range(cycles):
        th1, obj0 = em_step(model, th, deadline=deadline)
        if time.time() > deadline:
            return th1, obj0
        th2, _ = em_step(model, th1, deadline=deadline)
        if time.time() > deadline:
            return th2, obj0
        r = th1 - th; v = th2 - th1 - r
        alpha = min(-math.sqrt((r @ r) / max(v @ v, 1e-300)), -1.0)
        best_th = th2
        while True:
            cand = th - 2 * alpha * r + alpha * alpha * v
            try:
                cand, objc = em_step(model, cand, deadline=deadline)
                if objc >= pen_loglik(model, th2):
                    best_th = cand
                    break
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                pass
            if alpha >= -1.0 or time.time() > deadline:
                break
            alpha = (alpha - 1.0) / 2
        if log:
            log(f"squarem {cyc} pen.loglik {obj0:.2f} alpha {alpha:.2f} sig {math.exp(best_th[-1]):.3f} t {time.time() - T0:.0f}s")
        th = best_th
        if obj0 - prev < tol or time.time() > deadline:
            break
        prev = obj0
    return th, obj0


def run_lbfgs(model, th, maxiter, deadline):
    best = {"x": th.copy()}

    def cb(xk):
        best["x"] = xk.copy()
        if time.time() > deadline:
            raise StopIteration
    try:
        return minimize(model.value_grad, th, jac=True, method="L-BFGS-B", callback=cb,
                        options=dict(maxiter=maxiter, maxcor=30, ftol=1e-13, gtol=1e-7)).x
    except StopIteration:
        return best["x"]


def initial(model, segs, conds):
    """Tilted-histogram landscape for G0, zero path deviations, moment estimates of sigma and D."""
    edges = np.concatenate([[model.lo], 0.5 * (np.unique(model.xs)[1:] + np.unique(model.xs)[:-1]), [model.hi]])
    xu = np.unique(model.xs)
    acc = np.zeros(len(xu)); wt = np.zeros(len(xu))
    for y, (f, _) in zip(segs, conds):
        hc, _ = np.histogram(y, bins=edges)
        hs = np.convolve(hc, np.ones(5) / 5, mode="same") + 0.5
        acc += (-np.log(hs / hs.sum()) + f * xu / KT) * hc
        wt += hc
    good = wt > 20
    Gu = np.interp(xu, xu[good], (acc / np.maximum(wt, 1))[good])
    xL, xR = xu[good][0], xu[good][-1]
    Gu = Gu + 2.0 * np.clip(xL - xu, 0, None) ** 2 + 2.0 * np.clip(xu - xR, 0, None) ** 2
    G = np.interp(model.xs, xu, Gu)
    c = np.linalg.lstsq(model.BG, G - G.min(), rcond=None)[0]
    c0 = c1 = c2 = 0.0; cnt = 0; dsum = 0.0
    for y, (_, dt) in zip(segs, conds):
        d = np.diff(y); d = d - d.mean()
        c0 += float((d * d).sum()); c1 += float((d[1:] * d[:-1]).sum()); c2 += float((d[2:] * d[:-2]).sum())
        cnt += len(d); dsum += dt * len(d)
    c0, c1, c2 = c0 / cnt, c1 / cnt, c2 / cnt
    ur = max(c1 + c0 / 2, 1e-3 * c0)
    r = float(np.clip(1 + c2 / ur, 0.05, 0.95))
    u = ur / r
    sig0 = math.sqrt(float(np.clip(c0 / 2 - u, 0.01, 9.0)))
    D0 = float(np.clip(u * (-math.log(r)) / (1 - r) / (dsum / cnt), 0.3, 200.0))
    nf = len(model.free)
    return np.concatenate([c, np.zeros(nf), np.zeros(nf), np.full(model.nD, math.log(D0)), [math.log(sig0)]])


def symmetry_breaking(model, th, beta):
    """Path 1 raised over the inner half of the branch interval and lowered over the outer half; path 2 the
    opposite (amplitude beta kT)."""
    xk = model.xl + (model.xr - model.xl) * (np.arange(model.nP) / (model.nP - 1))
    phi = np.sin(2 * np.pi * (xk - model.xl) / (model.xr - model.xl))[model.free]
    th = th.copy()
    nG, nf = model.nG, len(model.free)
    th[nG:nG + nf] = beta * phi
    th[nG + nf:nG + 2 * nf] = -beta * phi
    return th


def estimate(segs, conds, xl, xr, frac=0.25, log=None):
    allY = np.concatenate(segs)
    lo = float(np.quantile(allY, 0.0005)) - 1.0
    hi = float(np.quantile(allY, 0.9995)) + 1.0
    sub = [y[: max(2000, int(len(y) * frac))] for y in segs]
    m1 = Model(sub, conds, lo, hi, xl, xr)
    th0 = initial(m1, segs, conds)
    # the paths are exchangeable, so one symmetry-breaking start covers both labellings
    th, _ = run_em(m1, symmetry_breaking(m1, th0, 1.0), 40, T0 + 0.4 * TIME_BUDGET, tol=0.2, log=log)
    best = (th, None)
    m2 = Model(segs, conds, lo, hi, xl, xr)
    # a few EM cycles on all data, then L-BFGS until convergence or the deadline: EM is slow along the weakly
    # determined directions of the path profiles, quasi-Newton is not
    th, _ = run_em(m2, best[0], 4, T0 + 0.6 * TIME_BUDGET, tol=0.5, log=log)
    th = run_lbfgs(m2, th, 400, T0 + TIME_BUDGET)
    return m2, th


def load(data_dir):
    tr = pd.read_csv(os.path.join(data_dir, "trajectories.csv"))
    obs = pd.read_csv(os.path.join(data_dir, "traces.csv"))
    with open(os.path.join(data_dir, "query.json")) as fh:
        q = json.load(fh)
    groups = {k: g["extension_nm"].to_numpy(float) for k, g in obs.groupby("trajectory", sort=False)}
    segs, conds = [], []
    for row in tr.itertuples():
        segs.append(groups[row.trajectory]); conds.append((float(row.force_pN), float(row.interval_ms)))
    return segs, conds, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    segs, conds, q = load(a.data_dir)
    m, th = estimate(segs, conds, q["branch_start_nm"], q["branch_end_nm"])
    t_ab, t_ba = m.mfpt(th, q["force_pN"], q["a_nm"], q["b_nm"])
    with open(a.output, "w") as fh:
        json.dump({"tau_ab_ms": t_ab, "tau_ba_ms": t_ba}, fh)


if __name__ == "__main__":
    main()
