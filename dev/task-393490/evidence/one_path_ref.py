"""The v1 reference (ONE-path diffusion), kept as the negative control one_path of the two-path task.

Model: each trajectory samples, every interval_ms, the extension x(t) of a 1D Smoluchowski diffusion with
stationary density exp(-U_f), U_f(x) = G0(x) - f x / kT, position-dependent diffusivity D(x), plus white
Gaussian noise of SD sigma. Method: exact likelihood of the observations given (G0, D, sigma) through a
finite-volume reversible CTMC on a uniform grid (cell width h ~ 0.33 nm), its exact propagator expm(Q dt)
for each (force, interval), and a windowed forward-backward pass; G0 is a cubic B-spline (knots every
1.5 nm), ln D a cubic B-spline (7 functions), both with a light second-difference roughness penalty. The
gradient is exact (expected transition counts -> Frechet adjoint of expm -> generator -> spline coefficients).
Fit: EM (E-step = forward-backward, M-step = L-BFGS on the expected complete-data log-likelihood, which needs no
pass over the data) accelerated by SQUAREM, first on the first quarter of every trajectory, then on all the
data, then a short L-BFGS polish of the exact penalised log-likelihood while time remains. The MFPTs at the target force follow from the
fitted G0 and D by the closed-form quadrature T_ab = int_a^b e^U / D int_lo^y e^-U, T_ba likewise.
"""
import argparse
import json
import math
import os
import time

# The matrices are small (about 100 x 100): multi-threaded BLAS only adds contention with the Numba threads that do
# the heavy work, and slows every matrix exponential by an order of magnitude. Use one BLAS thread.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numba as nb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.interpolate import BSpline  # noqa: E402
from scipy.linalg import expm, expm_frechet  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

KT = 4.11            # pN nm
H = 0.33             # grid cell (nm)
NSD = 5.5            # emission window (noise SDs)
T0 = time.time()
TIME_BUDGET = 450.0  # s, for the whole run (checked after every M-step iteration)


@nb.njit(cache=False, fastmath=True)
def fb_one(y, x, sig, P, PT, pi, w, nsd):
    n = len(x); K = len(y)
    h = x[1] - x[0]
    half = int(math.ceil(nsd * sig / h))
    lo_k = np.empty(K, np.int64); hi_k = np.empty(K, np.int64)
    for k in range(K):
        c = int(round((y[k] - x[0]) / h))
        lo_k[k] = min(max(c - half, 0), n); hi_k[k] = max(min(c + half + 1, n), 0)
        if hi_k[k] <= lo_k[k]:
            if c < 0:
                lo_k[k] = 0; hi_k[k] = min(half + 1, n)
            else:
                lo_k[k] = max(n - half - 1, 0); hi_k[k] = n
    W = 2 * half + 1
    A = np.zeros((K, W)); E = np.zeros((K, W)); cc = np.zeros(K)
    norm = 1.0 / (math.sqrt(2 * math.pi) * sig)
    inv = 1.0 / sig
    for k in range(K):
        for j in range(lo_k[k], hi_k[k]):
            d = (y[k] - x[j]) * inv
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
            a = max(l0, j - w); b = min(h0, j + w + 1)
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
        d = y[K - 1] - x[j]; s2 += A[K - 1, j - lo_k[K - 1]] * d * d
    if K == 1:
        for j in range(lo_k[0], hi_k[0]):
            g0[j] = A[0, j - lo_k[0]]
    for k in range(K - 1, 0, -1):
        l0 = lo_k[k - 1]; h0 = hi_k[k - 1]; l1 = lo_k[k]; h1 = hi_k[k]
        ic = 1.0 / cc[k]
        for j in range(l1, h1):
            eb[j - l1] = E[k, j - l1] * b[j - l1] * ic
        for i in range(l0, h0):
            a = max(l1, i - w); bb = min(h1, i + w + 1)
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
            d = y[k - 1] - x[i]
            s2 += gm * d * d
            if k == 1:
                g0[i] = gm
    return ll, N, s2, g0


@nb.njit(parallel=True, cache=False)
def fb_all(ys, starts, lens, x, sig, P_all, PT_all, pi_all, w, tidx, nsd):
    T = len(starts); n = len(x)
    ll = np.zeros(T); Nc = np.zeros((T, n, n)); s2 = np.zeros(T); g0 = np.zeros((T, n))
    for t in nb.prange(T):
        q = tidx[t]
        l, N, s, g = fb_one(ys[starts[t]:starts[t] + lens[t]], x, sig, P_all[q], PT_all[q], pi_all[q], w, nsd)
        ll[t] = l; Nc[t] = N; s2[t] = s; g0[t] = g
    return ll, Nc, s2, g0


def bspline(x, lo, hi, nb_, k=3):
    t = np.concatenate([[lo] * k, np.linspace(lo, hi, nb_ - k + 1), [hi] * k])
    return BSpline.design_matrix(np.clip(x, lo, hi), t, k).toarray(), t


class Model:
    def __init__(self, segs, conds, lo, hi, nD=14, lamG=0.05, lamD=0.5):
        """segs: list of observation arrays; conds: list of (force, dt) per segment."""
        n = int(round((hi - lo) / H))
        self.h = (hi - lo) / n
        self.edges = lo + self.h * np.arange(n + 1)
        self.x = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.n, self.lo, self.hi = n, lo, hi
        self.nG = int(round((hi - lo) / 0.75)) + 3
        self.nD = nD
        self.BG, self.tG = bspline(self.x, lo, hi, self.nG)
        self.BD, self.tD = bspline(self.edges[1:-1], lo, hi, nD)
        keys = sorted(set(conds))
        self.keys = keys
        self.tidx = np.array([keys.index(c) for c in conds], np.int64)
        self.ys = np.concatenate(segs).astype(np.float64)
        self.lens = np.array([len(s) for s in segs], np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.lens)[:-1]]).astype(np.int64)
        self.Ntot = len(self.ys)
        self.lamG, self.lamD = lamG, lamD

    def split(self, th):
        return th[:self.nG], th[self.nG:self.nG + self.nD], th[-1]

    def propagators(self, th):
        c, d, ls = self.split(th)
        G = self.BG @ c
        a = np.exp(self.BD @ d) / self.h ** 2
        n = self.n
        i = np.arange(n - 1)
        out = []
        for f, dt in self.keys:
            U = G - f * self.x / KT
            dU = np.diff(U)
            up = a * np.exp(-dU / 2); dn = a * np.exp(dU / 2)
            Q = np.zeros((n, n))
            Q[i, i + 1] = up; Q[i + 1, i] = dn
            Q[np.arange(n), np.arange(n)] = -Q.sum(1)
            pi = np.exp(-(U - U.min())); pi /= pi.sum()
            out.append((Q, up, dn, dt, pi))
        return out

    def estep(self, th, props=None):
        """Forward-backward: log-likelihood and the sufficient statistics (per condition: expected transition
        counts N, gamma_0 sums, number of trajectories; total sum of gamma (y - x)^2)."""
        props = props or self.propagators(th)
        sig = math.exp(th[-1])
        Ps = [np.maximum(expm(Q * dt), 1e-300) for Q, _, _, dt, _ in props]
        w = 1
        for P in Ps:
            idx = np.argwhere(P > 1e-14)
            w = max(w, int(np.abs(idx[:, 0] - idx[:, 1]).max()))
        ll, Nc, s2, g0 = fb_all(self.ys, self.starts, self.lens, self.x, sig, np.array(Ps),
                                np.array([np.ascontiguousarray(P.T) for P in Ps]),
                                np.array([p[4] for p in props]), w, self.tidx, NSD)
        stats = []
        for q in range(len(props)):
            sel = self.tidx == q
            stats.append((Nc[sel].sum(0), g0[sel].sum(0), int(sel.sum())))
        return float(ll.sum()), (stats, float(s2.sum()))

    def penalty(self, c, d):
        D2 = np.diff(c, 2); E2 = np.diff(d, 2)
        pen = self.lamG * (D2 ** 2).sum() + self.lamD * (E2 ** 2).sum()
        gpc = np.zeros_like(c); gpc[:-2] += D2; gpc[1:-1] -= 2 * D2; gpc[2:] += D2
        gpd = np.zeros_like(d); gpd[:-2] += E2; gpd[1:-1] -= 2 * E2; gpd[2:] += E2
        return pen, 2 * self.lamG * gpc, 2 * self.lamD * gpd

    def stats_grad(self, th, props, stats, want_value=False):
        """Gradient (and optionally value) of the EM surrogate sum N log P + sum g0 log pi + emission terms in th;
        at the th of the E-step this gradient equals the gradient of the log-likelihood (Fisher identity)."""
        sts, s2 = stats
        c, d, ls = self.split(th)
        sig = math.exp(ls)
        n = self.n
        i = np.arange(n - 1)
        gG = np.zeros(n); gD = np.zeros(n - 1)
        val = 0.0
        for (Q, up, dn, dt, pi), (N, g0, cnt) in zip(props, sts):
            P = np.maximum(expm(Q * dt), 1e-300)
            if want_value:
                nz = N > 0
                val += float((N[nz] * np.log(P[nz])).sum() + (g0 * np.log(np.maximum(pi, 1e-300))).sum())
            _, M = expm_frechet(Q.T * dt, N / P, compute_expm=True)
            M *= dt
            dup = (M[i, i + 1] - M[i, i]) * up
            ddn = (M[i + 1, i] - M[i + 1, i + 1]) * dn
            gD += dup + ddn
            gU = np.zeros(n)
            gU[i + 1] += -0.5 * dup + 0.5 * ddn
            gU[i] += 0.5 * dup - 0.5 * ddn
            gU += -g0 + cnt * pi
            gG += gU
        pen, gpc, gpd = self.penalty(c, d)
        val += -self.Ntot * (ls + 0.5 * math.log(2 * math.pi)) - s2 / (2 * sig ** 2) - pen
        grad = np.concatenate([self.BG.T @ gG - gpc, self.BD.T @ gD - gpd, [s2 / sig ** 2 - self.Ntot]])
        return val, grad

    def value_grad(self, th):
        props = self.propagators(th)
        ll, stats = self.estep(th, props)
        c, d, _ = self.split(th)
        _, g = self.stats_grad(th, props, stats)
        return -(ll - self.penalty(c, d)[0]), -g

    def mfpt(self, th, force, a, b, nq=20001):
        c, d, _ = self.split(th)
        xq = np.linspace(self.lo, self.hi, nq)
        U = BSpline(self.tG, c, 3)(xq) - force * xq / KT
        lnD = BSpline(self.tD, d, 3)(xq)
        m = U.min()
        wq = np.exp(-(U - m))
        cw = np.concatenate([[0.0], np.cumsum(0.5 * (wq[1:] + wq[:-1]) * (xq[1] - xq[0]))])
        sel = (xq >= a) & (xq <= b)
        gs = np.exp(U[sel] - m - lnD[sel])
        return float(np.trapz(gs * cw[sel], xq[sel])), float(np.trapz(gs * (cw[-1] - cw[sel]), xq[sel]))


def initial(model, segs, conds):
    acc = np.zeros(model.n); wt = np.zeros(model.n)
    for y, (f, _) in zip(segs, conds):
        hc, _ = np.histogram(y, bins=model.edges)
        hs = np.convolve(hc, np.ones(5) / 5, mode="same") + 0.5
        acc += (-np.log(hs / hs.sum()) + f * model.x / KT) * hc
        wt += hc
    good = wt > 20
    G = np.interp(model.x, model.x[good], (acc / np.maximum(wt, 1))[good])
    xl, xr = model.x[good][0], model.x[good][-1]
    G = G + 2.0 * np.clip(xl - model.x, 0, None) ** 2 + 2.0 * np.clip(model.x - xr, 0, None) ** 2
    c = np.linalg.lstsq(model.BG, G - G.min(), rcond=None)[0]
    # noise and diffusivity from the first three autocovariances of the increments, treating x as locally AR(1):
    # c0 = 2 s2 + 2u, c1 = -s2 - u (1 - r), c2 = -u r (1 - r), u = Var(x)(1 - r)
    c0 = c1 = c2 = 0.0; cnt = 0; dsum = 0.0
    for y, (_, dt) in zip(segs, conds):
        d = np.diff(y); d = d - d.mean()
        c0 += float((d * d).sum()); c1 += float((d[1:] * d[:-1]).sum()); c2 += float((d[2:] * d[:-2]).sum())
        cnt += len(d); dsum += dt * len(d)
    c0, c1, c2 = c0 / cnt, c1 / cnt, c2 / cnt
    ur = c1 + c0 / 2
    ur = max(ur, 1e-3 * c0)
    r = float(np.clip(1 + c2 / ur, 0.05, 0.95))
    u = ur / r
    s2 = float(np.clip(c0 / 2 - u, 0.01, 9.0))
    sig0 = math.sqrt(s2)
    # D: short-lag diffusion of the latent increments, Var(dx) = 2u ~ 2 D dt (1 - r) / (-ln r) for an AR(1)
    D0 = float(np.clip(u * (-math.log(r)) / (1 - r) / (dsum / cnt), 0.3, 200.0))
    return np.concatenate([c, np.full(model.nD, math.log(D0)), [math.log(sig0)]])


def em_step(model, th, inner=60, deadline=float("inf")):
    """One EM update and the log-likelihood (penalised) at th. The M-step stops at its last iterate once the
    deadline has passed."""
    props = model.propagators(th)
    ll, stats = model.estep(th, props)
    c, d, _ = model.split(th)
    obj = ll - model.penalty(c, d)[0]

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
    c, d, _ = model.split(th)
    return ll - model.penalty(c, d)[0]


def run_em(model, th, cycles, deadline, tol=0.5, log=None):
    """EM accelerated by SQUAREM (Varadhan and Roland 2008, scheme S3): two EM steps, a squared
    extrapolation, one stabilising EM step; the extrapolation is accepted only if it does not lower the
    penalised log-likelihood. Stops when a cycle gains less than tol."""
    prev = -np.inf
    for cyc in range(cycles):
        th1, obj0 = em_step(model, th, deadline=deadline)
        if time.time() > deadline:
            return th1
        th2, obj1 = em_step(model, th1, deadline=deadline)
        if time.time() > deadline:
            return th2
        r = th1 - th; v = th2 - th1 - r
        alpha = -math.sqrt((r @ r) / max(v @ v, 1e-300))
        alpha = min(alpha, -1.0)
        best_th = th2
        while True:
            cand = th - 2 * alpha * r + alpha * alpha * v
            try:
                cand, objc = em_step(model, cand, deadline=deadline)
                obj2 = pen_loglik(model, th2)
                if objc >= obj2:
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
    return th


def run_lbfgs(model, th, maxiter, deadline):
    best = {"x": th.copy()}

    def cb(xk):
        best["x"] = xk.copy()
        if time.time() > deadline:
            raise StopIteration

    try:
        r = minimize(model.value_grad, th, jac=True, method="L-BFGS-B", callback=cb,
                     options=dict(maxiter=maxiter, maxcor=20, ftol=1e-12, gtol=1e-6))
        return r.x
    except StopIteration:
        return best["x"]


def load(data_dir):
    tr = pd.read_csv(os.path.join(data_dir, "trajectories.csv"))
    obs = pd.read_csv(os.path.join(data_dir, "traces.csv"))
    with open(os.path.join(data_dir, "query.json")) as fh:
        tgt = json.load(fh)
    groups = {k: g["extension_nm"].to_numpy(float) for k, g in obs.groupby("trajectory", sort=False)}
    segs, conds = [], []
    for row in tr.itertuples():
        segs.append(groups[row.trajectory]); conds.append((float(row.force_pN), float(row.interval_ms)))
    return segs, conds, tgt


def estimate(segs, conds, frac=0.25, log=None):
    allY = np.concatenate(segs)
    lo = float(np.quantile(allY, 0.0005)) - 1.0
    hi = float(np.quantile(allY, 0.9995)) + 1.0
    sub = [y[: max(2000, int(len(y) * frac))] for y in segs]
    m1 = Model(sub, conds, lo, hi)
    th = initial(m1, segs, conds)
    th = run_em(m1, th, 40, T0 + 0.35 * TIME_BUDGET, tol=0.2, log=log)
    m2 = Model(segs, conds, lo, hi)
    th = run_em(m2, th, 40, T0 + 0.85 * TIME_BUDGET, tol=0.5, log=log)
    th = run_lbfgs(m2, th, 40, T0 + TIME_BUDGET)
    return m2, th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    segs, conds, tgt = load(a.data_dir)
    m, th = estimate(segs, conds)
    t_ab, t_ba = m.mfpt(th, tgt["force_pN"], tgt["a_nm"], tgt["b_nm"])
    with open(a.output, "w") as fh:
        json.dump({"tau_ab_ms": t_ab, "tau_ba_ms": t_ba}, fh)


if __name__ == "__main__":
    main()
