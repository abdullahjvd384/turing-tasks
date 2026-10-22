"""Reference estimator for patient-initiated-visit-multistate-progression (v2).

Model (as stated in the instruction). Patient i's true condition X(t) in {1, 2, 3} is a continuous-time
Markov chain with death from every condition; its worsening intensities are Z_i q12 (1 -> 2) and Z_i q23
(2 -> 3), where Z_i is an unobserved relapse-proneness factor (independent across patients and of the entry
condition, mean 1, between 1/4 and 4, distribution not given); recovery intensities q21, q32 and death
intensities d1, d2, d3 are common. Visits after the entry visit come from two sources: routine visits with
intensity g(u) lam[X(t)] (u = time since the previous visit, g an unknown positive function), and urgent
visits: at each worsening, if no urgent visit is pending, one is booked with probability beta and takes place
after an exponential delay of rate kappa, unless any visit happens first (which cancels it). Each visit
records the condition with adjacent misclassification. Scored: q12, q23 (population means of the patient-
level worsening intensities, since E[Z] = 1), q21, q32.

Exact likelihood given Z = z. The pair (condition, urgent visit pending) is a Markov chain on 6 states. Between
visits, while u lies in a piece where g = g_m, the joint density of "no visit, no death, state s" evolves by
alpha <- alpha expm(M s), with M the sub-generator: condition moves (a worsening from a no-pending state goes
to the pending copy with probability beta), death, and the routine hazard g_m lam_j plus kappa in pending
states on the diagonal. A visit with recorded condition o maps state (j, p) to (j, no pending) with weight
(g_m lam_j + kappa p) E[j, o]; the record ends with alpha . d (death) or alpha . 1 (end of study); the entry
visit gives alpha = (pi0 * E[:, o0], 0). M is block upper triangular (no-pending block, coupling, pending
block) with tridiagonal diagonal blocks whose off-diagonal products are positive, so its eigenvalues are real
and expm(M s) = V diag(exp(mu s)) V^-1 exactly.

Heterogeneity: Z is integrated out nonparametrically on a fixed grid of K = 5 atoms z_k log-spaced on
[1/4, 4] with free weights w (fixed-support NPMLE), L_i = sum_k w_k L_i(c_k), c_k = z_k / sum_j w_j z_j, so the
factor has mean 1 and q12, q23 are themselves the scored population means.

g: piecewise constant on 10 pieces with knots at quantiles of the observed gaps (one piece fixed at 1), weak
smoothness prior on neighbouring ln g. All parameters are fitted jointly by L-BFGS-B with exact gradients from
a forward-backward adjoint: for a factor F of L = a^T F b, d log L / dF = a b^T / (a^T F b); for
F = expm(M s), d log L / dM = V^-T (Phi o (x y^T)) V^T / den with x = V^T a, y = V^-1 b,
Phi_ij = (e^{mu_i s} - e^{mu_j s}) / (mu_i - mu_j) (s e^{mu_i s} on the diagonal). Numba, parallel over
patients. Start: the homogeneous model without urgent visits, then with urgent visits, then the full model.

Output: {"q12": ..., "q21": ..., "q23": ..., "q32": ...} per day.
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import numba

N_PIECES = 10
K_GRID = 5
Z_GRID = np.exp(np.linspace(np.log(0.25), np.log(4.0), K_GRID))
N_BLOCKS = 16                     # parallel accumulator blocks


# ----------------------------------------------------------------------------- data


def load(data_dir):
    v = pd.read_csv(os.path.join(data_dir, "visits.csv"))
    pt = pd.read_csv(os.path.join(data_dir, "patients.csv"))
    v = v.sort_values(["patient", "time"], kind="mergesort")
    pt = pt.set_index("patient").sort_index()
    return v, pt


def knots_from(v):
    t = v["time"].to_numpy()
    pid = v["patient"].to_numpy()
    gaps = np.diff(t)[pid[1:] == pid[:-1]]
    return np.unique(np.round(np.quantile(gaps, np.linspace(0, 1, N_PIECES + 1)[1:-1]), 3))


def build(v, pt, knots):
    """Per patient, the factors in time order: segments (type 0: g piece m, length s) and visits (type 1: g
    piece of the gap length m, recorded condition o); then the end (1 death, 2 end of study)."""
    knots = np.asarray(knots, float)
    edges = np.r_[0.0, knots, np.inf]
    ftype, fm, flen, fobs = [], [], [], []
    p0, pn, pend, pobs0 = [], [], [], []
    times = v["time"].to_numpy(float)
    conds = v["condition"].to_numpy(np.int64) - 1
    pids = v["patient"].to_numpy(np.int64)
    bounds = np.flatnonzero(np.r_[True, pids[1:] != pids[:-1], True])
    exit_t = pt["exit"].to_dict()
    died = pt["died"].to_dict()
    for b in range(len(bounds) - 1):
        lo, hi = bounds[b], bounds[b + 1]
        p = int(pids[lo])
        p0.append(len(ftype))
        pobs0.append(int(conds[lo]))
        ends = list(times[lo + 1:hi]) + [float(exit_t[p])]
        start = times[lo]
        for k, tend in enumerate(ends):
            dur = max(tend - start, 0.0)
            for m in range(len(edges) - 1):
                if dur <= edges[m]:
                    break
                s = min(dur, edges[m + 1]) - edges[m]
                if s > 0:
                    ftype.append(0); fm.append(m); flen.append(s); fobs.append(-1)
            if k < len(ends) - 1:
                ftype.append(1); fm.append(int(np.searchsorted(knots, dur, side="right"))); flen.append(0.0)
                fobs.append(int(conds[lo + 1 + k]))
            start = tend
        pn.append(len(ftype) - p0[-1])
        pend.append(1 if int(died[p]) == 1 else 2)
    a = lambda x, t: np.asarray(x, t)
    return dict(ftype=a(ftype, np.int64), fm=a(fm, np.int64), flen=a(flen, float), fobs=a(fobs, np.int64),
                p0=a(p0, np.int64), pn=a(pn, np.int64), pend=a(pend, np.int64), pobs0=a(pobs0, np.int64),
                pieces=len(knots) + 1)


# ----------------------------------------------------------------------------- kernel


@numba.njit(cache=False)
def _one(p, ii, V, Vi, mu, hz, sj, Em, pi0, dv, logw, ftype, fm, flen, fobs, p0, pn, pend, pobs0,
         ll, S, gh, gE, gpi, gd, rho):
    """One patient: its log-likelihood into ll[p] and its gradient contributions into block ii of the
    accumulators (forward pass per grid atom, then a backward pass weighted by the atom's posterior)."""
    K = mu.shape[0]
    N = mu.shape[2]
    nf = pn[p]
    f0 = p0[p]
    A = np.empty((K, nf + 1, N))
    lk = np.empty(K)
    a = np.empty(N)
    w = np.empty(N)
    for k in range(K):
        for j in range(N):
            a[j] = 0.0
        s = 0.0
        for j in range(3):
            a[j] = pi0[j] * Em[j, pobs0[p]]
            s += a[j]
        lsum = math.log(s)
        for j in range(3):
            a[j] /= s
        for t in range(nf):
            fi = f0 + t
            for j in range(N):
                A[k, t, j] = a[j]
            m = fm[fi]
            if ftype[fi] == 0:
                L = flen[fi]
                for i in range(N):
                    acc = 0.0
                    for j in range(N):
                        acc += a[j] * V[k, m, j, i]
                    w[i] = acc * math.exp(mu[k, m, i] * L)
                for j in range(N):
                    acc = 0.0
                    for i in range(N):
                        acc += w[i] * Vi[k, m, i, j]
                    a[j] = max(acc, 0.0)
            else:
                o = fobs[fi]
                for j in range(N):
                    w[j] = 0.0
                for j in range(N):
                    w[sj[j]] += a[j] * hz[m, j] * Em[sj[j], o]
                s = 0.0
                for j in range(N):
                    s += w[j]
                if s <= 0.0:
                    s = 1e-300
                lsum += math.log(s)
                for j in range(N):
                    a[j] = w[j] / s
        for j in range(N):
            A[k, nf, j] = a[j]
        s = 0.0
        for j in range(N):
            s += a[j] * (dv[sj[j]] if pend[p] == 1 else 1.0)
        if s <= 0.0:
            s = 1e-300
        lk[k] = lsum + math.log(s)
    mx = -1e300
    for k in range(K):
        if logw[k] + lk[k] > mx:
            mx = logw[k] + lk[k]
    tot = 0.0
    for k in range(K):
        tot += math.exp(logw[k] + lk[k] - mx)
    ll[p] = mx + math.log(tot)
    b = np.empty(N)
    x = np.empty(N)
    y = np.empty(N)
    ex = np.empty(N)
    for k in range(K):
        r = math.exp(logw[k] + lk[k] - ll[p])
        rho[ii, k] += r
        if r < 1e-8:
            continue
        den = 0.0
        for j in range(N):
            b[j] = dv[sj[j]] if pend[p] == 1 else 1.0
            den += A[k, nf, j] * b[j]
        if pend[p] == 1:
            for j in range(N):
                gd[ii, sj[j]] += r * A[k, nf, j] / den
        s = 0.0
        for j in range(N):
            s += b[j]
        for j in range(N):
            b[j] /= s
        for t in range(nf - 1, -1, -1):
            fi = f0 + t
            m = fm[fi]
            if ftype[fi] == 0:
                L = flen[fi]
                for i in range(N):
                    ax = 0.0
                    by = 0.0
                    for j in range(N):
                        ax += V[k, m, j, i] * A[k, t, j]
                        by += Vi[k, m, i, j] * b[j]
                    x[i] = ax
                    y[i] = by
                    ex[i] = math.exp(mu[k, m, i] * L)
                den = 0.0
                for i in range(N):
                    den += x[i] * ex[i] * y[i]
                if den <= 0.0:
                    den = 1e-300
                for i in range(N):
                    for j in range(N):
                        if i == j:
                            phi = L * ex[i]
                        else:
                            dmu = mu[k, m, i] - mu[k, m, j]
                            dl = dmu * L
                            if abs(dl) > 1e-3:
                                phi = (ex[i] - ex[j]) / dmu
                            elif abs(dl) > 1e-12:
                                phi = ex[j] * math.expm1(dl) / dmu
                            else:
                                phi = L * ex[j]
                        S[ii, k, m, i, j] += r * phi * x[i] * y[j] / den
                for j in range(N):
                    acc = 0.0
                    for i in range(N):
                        acc += V[k, m, j, i] * ex[i] * y[i]
                    b[j] = max(acc, 0.0)
            else:
                o = fobs[fi]
                den = 0.0
                for j in range(N):
                    den += A[k, t, j] * hz[m, j] * Em[sj[j], o] * b[sj[j]]
                if den <= 0.0:
                    den = 1e-300
                for j in range(N):
                    gam = A[k, t, j] * hz[m, j] * Em[sj[j], o] * b[sj[j]] / den
                    gh[ii, m, j] += r * gam / hz[m, j]
                    gE[ii, sj[j], o] += r * gam / Em[sj[j], o]
                for j in range(N):
                    w[j] = b[sj[j]] * hz[m, j] * Em[sj[j], o]
                for j in range(N):
                    b[j] = w[j]
            s = 0.0
            for j in range(N):
                s += b[j]
            if s <= 0.0:
                s = 1e-300
            for j in range(N):
                b[j] /= s
        o0 = pobs0[p]
        den = 0.0
        for j in range(3):
            den += pi0[j] * Em[j, o0] * b[j]
        for j in range(3):
            gam = pi0[j] * Em[j, o0] * b[j] / den
            gpi[ii, j] += r * gam / pi0[j]
            gE[ii, j, o0] += r * gam / Em[j, o0]


@numba.njit(parallel=True, cache=False)
def _kernel(nb, V, Vi, mu, hz, sj, Em, pi0, dv, logw, ftype, fm, flen, fobs, p0, pn, pend, pobs0):
    """All patients, in nb interleaved blocks (one accumulator set per block, so the parallel loop over blocks
    has no shared writes). Returns ll (per patient) and, per block, S (adjoint of every segment matrix, per grid
    atom and piece), gh (d logL / d hz[m, s] from visit factors), gE (d/dEm), gpi (d/dpi0), gd (d/dd at deaths)
    and rho (summed posteriors of the grid atoms). State s has condition sj[s]; a visit maps s to state sj[s]
    (the no-pending copy) with weight hz[m, s] * Em[sj[s], o]."""
    n = p0.shape[0]
    K = mu.shape[0]
    P = mu.shape[1]
    N = mu.shape[2]
    ll = np.zeros(n)
    S = np.zeros((nb, K, P, N, N))
    gh = np.zeros((nb, P, N))
    gE = np.zeros((nb, 3, 3))
    gpi = np.zeros((nb, 3))
    gd = np.zeros((nb, 3))
    rho = np.zeros((nb, K))
    for bb in numba.prange(nb):
        for p in range(bb, n, nb):
            _one(p, bb, V, Vi, mu, hz, sj, Em, pi0, dv, logw, ftype, fm, flen, fobs, p0, pn, pend, pobs0,
                 ll, S, gh, gE, gpi, gd, rho)
    return ll, S, gh, gE, gpi, gd, rho


# ----------------------------------------------------------------------------- model


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class Model:
    """het: 'npmle' (reference: free weights on the fixed grid), 'homog' (no heterogeneity), 'gamma' (weights
    proportional to a gamma(s, s) density on the grid), 'atoms2' (two free atoms and a free weight).
    trig: model the urgent visits (6 states) or not (3 states). visits: model the visit process (False =
    condition on the visit times). misclass: model misclassification. g: 'free' or 'const'. The shortcut
    variants are used only by the negative controls."""

    def __init__(self, data, het="npmle", trig=True, visits=True, misclass=True, g="free"):
        self.d, self.het, self.visits, self.misclass, self.gmode = data, het, visits, misclass, g
        self.trig = bool(trig and visits)
        self.P = data["pieces"]
        self.ref = self.P // 2
        self.N = 6 if self.trig else 3
        self.sj = np.array([0, 1, 2, 0, 1, 2] if self.trig else [0, 1, 2], np.int64)
        names = ["lq12", "lq21", "lq23", "lq32", "ld1", "ld2", "ld3"]
        if visits:
            names += ["ll1", "ll2", "ll3"]
            if g == "free":
                names += [f"lg{m}" for m in range(self.P) if m != self.ref]
        if self.trig:
            names += ["bbeta", "lkap"]
        if misclass:
            names += ["e12", "e21", "e23", "e32"]
        names += ["p1", "p2"]
        if het == "npmle":
            names += [f"a{k}" for k in range(1, K_GRID)]
        elif het == "gamma":
            names += ["lshape"]
        elif het == "atoms2":
            names += ["lz1", "lz2", "a1"]
        self.names = names
        self.ix = {n: i for i, n in enumerate(names)}

    def grid(self, th):
        x = lambda n: th[self.ix[n]]
        if self.het == "homog":
            return np.array([1.0]), np.array([0.0])
        if self.het == "npmle":
            a = np.r_[0.0, [x(f"a{k}") for k in range(1, K_GRID)]]
            return Z_GRID.copy(), a - np.logaddexp.reduce(a)
        if self.het == "gamma":
            s = math.exp(x("lshape"))
            a = s * np.log(Z_GRID) - s * Z_GRID
            return Z_GRID.copy(), a - np.logaddexp.reduce(a)
        z = np.exp([x("lz1"), x("lz2")])
        a = np.array([0.0, x("a1")])
        return z, a - np.logaddexp.reduce(a)

    def unpack(self, th):
        x = lambda n: th[self.ix[n]]
        q = np.exp([x("lq12"), x("lq21"), x("lq23"), x("lq32")])
        dv = np.exp([x("ld1"), x("ld2"), x("ld3")])
        lam = np.exp([x("ll1"), x("ll2"), x("ll3")]) if self.visits else np.zeros(3)
        lg = np.zeros(self.P)
        if self.visits and self.gmode == "free":
            for m in range(self.P):
                if m != self.ref:
                    lg[m] = x(f"lg{m}")
        gv = np.exp(lg) if self.visits else np.zeros(self.P)
        beta = float(_sig(x("bbeta"))) if self.trig else 0.0
        kap = math.exp(x("lkap")) if self.trig else 0.0
        e = 0.3 * _sig(np.array([x("e12"), x("e21"), x("e23"), x("e32")])) if self.misclass else np.zeros(4)
        Em = np.array([[1 - e[0], e[0], 0.0], [e[1], 1 - e[1] - e[2], e[2]], [0.0, e[3], 1 - e[3]]])
        zz = np.array([0.0, x("p1"), x("p2")])
        pi0 = np.exp(zz - zz.max()); pi0 /= pi0.sum()
        return q, dv, lam, gv, beta, kap, e, Em, pi0

    def report(self, th):
        q = self.unpack(th)[0]
        return {"q12": float(q[0]), "q21": float(q[1]), "q23": float(q[2]), "q32": float(q[3])}

    def _M(self, r12, r23, q21, q32, dv, h, beta, kap):
        """Sub-generator; h = routine visit hazards per condition (g_m lam_j)."""
        N = self.N
        M = np.zeros((N, N))
        if not self.trig:
            M[0, 1] = r12; M[1, 0] = q21; M[1, 2] = r23; M[2, 1] = q32
        else:
            M[0, 1] = r12 * (1 - beta); M[0, 4] = r12 * beta
            M[1, 0] = q21; M[1, 2] = r23 * (1 - beta); M[1, 5] = r23 * beta
            M[2, 1] = q32
            M[3, 4] = r12; M[4, 3] = q21; M[4, 5] = r23; M[5, 4] = q32
        for s in range(N):
            j = self.sj[s]
            M[s, s] = -(M[s].sum() + dv[j] + h[j] + (kap if s >= 3 else 0.0))
        return M

    def f(self, th):
        q, dv, lam, gv, beta, kap, e, Em, pi0 = self.unpack(th)
        z, lw = self.grid(th)
        K, P, N, sj = len(z), self.P, self.N, self.sj
        wk = np.exp(lw)
        mbar = float(np.sum(wk * z))
        c = z / mbar
        V = np.empty((K, P, N, N)); Vi = np.empty((K, P, N, N)); mu = np.empty((K, P, N))
        for k in range(K):
            for m in range(P):
                M = self._M(q[0] * c[k], q[2] * c[k], q[1], q[3], dv, gv[m] * lam, beta, kap)
                if N == 3:
                    dd = np.array([1.0, math.sqrt(M[1, 0] / M[0, 1]), math.sqrt(M[1, 0] / M[0, 1] * M[2, 1] / M[1, 2])])
                    Sm = (M * dd[None, :]) / dd[:, None]
                    ev, U = np.linalg.eigh(0.5 * (Sm + Sm.T))
                    mu[k, m] = ev; V[k, m] = dd[:, None] * U; Vi[k, m] = U.T / dd[None, :]
                else:
                    ev, U = np.linalg.eig(M)
                    mu[k, m] = ev.real; V[k, m] = U.real; Vi[k, m] = np.linalg.inv(U.real)
        if self.visits:
            hz = np.array([[gv[m] * lam[sj[s]] + (kap if s >= 3 else 0.0) for s in range(N)] for m in range(P)])
        else:
            hz = np.ones((P, N))
        d = self.d
        n = len(d["p0"])
        ll, S, gh, gE, gpi, gd, rho = _kernel(N_BLOCKS, V, Vi, mu, hz, sj, Em, pi0, dv, lw, d["ftype"], d["fm"],
                                              d["flen"], d["fobs"], d["p0"], d["pn"], d["pend"], d["pobs0"])
        tot_ll = ll.sum(); Ssum = S.sum(axis=0); gh = gh.sum(axis=0); gE = gE.sum(axis=0)
        gpi = gpi.sum(axis=0); gd = gd.sum(axis=0); rs = rho.sum(axis=0)
        W = np.einsum("kmia,kmij,kmbj->kmab", Vi, Ssum, V)           # d logL / d M_m(c_k)
        ix = self.ix
        g = np.zeros(len(self.names))

        def pat(entries):
            """<W, dM/dparam> per atom and piece for an off-diagonal pattern (diagonal compensation included)."""
            return sum(cf * (W[:, :, a_, b_] - W[:, :, a_, a_]) for a_, b_, cf in entries)
        if self.trig:
            P12 = [(0, 1, 1 - beta), (0, 4, beta), (3, 4, 1.0)]
            P23 = [(1, 2, 1 - beta), (1, 5, beta), (4, 5, 1.0)]
            P21 = [(1, 0, 1.0), (4, 3, 1.0)]
            P32 = [(2, 1, 1.0), (5, 4, 1.0)]
        else:
            P12, P23, P21, P32 = [(0, 1, 1.0)], [(1, 2, 1.0)], [(1, 0, 1.0)], [(2, 1, 1.0)]
        d12 = pat(P12).sum(axis=1)                                   # per atom k
        d23 = pat(P23).sum(axis=1)
        g[ix["lq12"]] = q[0] * np.sum(c * d12)
        g[ix["lq23"]] = q[2] * np.sum(c * d23)
        g[ix["lq21"]] = q[1] * pat(P21).sum()
        g[ix["lq32"]] = q[3] * pat(P32).sum()
        diag = np.einsum("kmss->s", W)
        for j in range(3):
            g[ix[f"ld{j + 1}"]] = dv[j] * (-np.sum(diag[sj == j]) + gd[j])
        if self.visits:
            dh = -np.einsum("kmss->ms", W) + gh                      # d logL / d hz[m, s]
            for j in range(3):
                g[ix[f"ll{j + 1}"]] = lam[j] * np.sum(gv[:, None] * dh[:, sj == j])
            if self.gmode == "free":
                for m in range(P):
                    if m != self.ref:
                        g[ix[f"lg{m}"]] = gv[m] * np.sum(lam[sj] * dh[m])
            if self.trig:
                g[ix["lkap"]] = kap * np.sum(dh[:, 3:])
                db = np.sum((q[0] * c)[:, None] * (W[:, :, 0, 4] - W[:, :, 0, 1])) + \
                    np.sum((q[2] * c)[:, None] * (W[:, :, 1, 5] - W[:, :, 1, 2]))
                g[ix["bbeta"]] = db * beta * (1 - beta)
        if self.misclass:
            xs = np.array([th[ix[nm]] for nm in ("e12", "e21", "e23", "e32")])
            de = 0.3 * _sig(xs) * (1 - _sig(xs))
            g[ix["e12"]] = (gE[0, 1] - gE[0, 0]) * de[0]
            g[ix["e21"]] = (gE[1, 0] - gE[1, 1]) * de[1]
            g[ix["e23"]] = (gE[1, 2] - gE[1, 1]) * de[2]
            g[ix["e32"]] = (gE[2, 1] - gE[2, 2]) * de[3]
        cpi = gpi @ pi0
        g[ix["p1"]] = pi0[1] * (gpi[1] - cpi)
        g[ix["p2"]] = pi0[2] * (gpi[2] - cpi)
        D = q[0] * d12 + q[2] * d23                                  # d logL / d c_k
        Dz = float(np.sum(D * z))
        ga = (rs - n * wk) - (Dz / mbar ** 2) * wk * (z - mbar)
        if self.het == "npmle":
            for k in range(1, K_GRID):
                g[ix[f"a{k}"]] = ga[k]
        elif self.het == "gamma":
            s_ = math.exp(th[ix["lshape"]])
            g[ix["lshape"]] = np.sum(ga * s_ * (np.log(Z_GRID) - Z_GRID))
        elif self.het == "atoms2":
            for k, nme in enumerate(("lz1", "lz2")):
                g[ix[nme]] = z[k] * (D[k] / mbar - (Dz / mbar ** 2) * wk[k])
            g[ix["a1"]] = ga[1]
        nll, grad = -tot_ll, -g
        if self.visits and self.gmode == "free":
            dl = np.diff(np.log(gv))
            nll += 0.5 * np.sum(dl ** 2) / 0.25
            pg = np.zeros(P); pg[1:] += dl / 0.25; pg[:-1] -= dl / 0.25
            for m in range(P):
                if m != self.ref:
                    grad[ix[f"lg{m}"]] += pg[m]
        return nll, grad

    def start(self, v, pt, prev=None):
        x = {}
        if prev is not None:
            x.update(prev)
        else:
            cnd = v["condition"].to_numpy() - 1
            t = v["time"].to_numpy()
            same = v["patient"].to_numpy()[1:] == v["patient"].to_numpy()[:-1]
            dt = np.diff(t)[same]
            a, b = cnd[:-1][same], cnd[1:][same]
            occ = np.bincount(a, weights=dt, minlength=3) + 1.0
            cnt = np.zeros((3, 3))
            np.add.at(cnt, (a, b), 1.0)
            rate = lambda i, j: max(cnt[i, j], 1.0) / occ[i]
            x["lq12"], x["lq21"], x["lq23"], x["lq32"] = np.log([rate(0, 1), rate(1, 0), rate(1, 2), rate(2, 1)])
            nd = pt["died"].sum() + 1.0
            tot = pt["exit"].sum()
            x["ld1"], x["ld2"], x["ld3"] = np.log([0.3 * nd / tot, nd / tot, 5 * nd / tot])
            nv = np.bincount(b, minlength=3) + 1.0
            x["ll1"], x["ll2"], x["ll3"] = np.log(nv / occ)
            for nm in ("e12", "e21", "e23", "e32"):
                x[nm] = math.log(0.1 / 0.2)
            x["p1"], x["p2"] = 0.0, -1.0
        defaults = {"lshape": math.log(4.0), "lz1": math.log(0.7), "lz2": math.log(2.0), "a1": -1.0,
                    "bbeta": 0.0, "lkap": math.log(1 / 10.0)}
        th = np.zeros(len(self.names))
        for nm, i in self.ix.items():
            th[i] = x.get(nm, defaults.get(nm, 0.0))
        return th


def _min(fun, x0, maxiter=600):
    # stops once a full step changes the log-likelihood (about 2e5) by less than about 1e-3: far below what
    # moves an estimate (the standard errors of ln q correspond to a curvature of hundreds of units)
    return minimize(fun, x0, jac=True, method="L-BFGS-B",
                    options=dict(maxiter=maxiter, maxfun=2 * maxiter, ftol=5e-9, gtol=1e-3))


def fit(data_dir, het="npmle", trig=True, visits=True, misclass=True, g="free", return_model=False, fix=None,
        x0=None):
    """Stage 1: homogeneous model without urgent visits from crude starts; stage 2: the requested model from it.
    `fix` = {parameter: value} holds parameters fixed and `x0` warm-starts the free ones (profile likelihood;
    evidence only)."""
    v, pt = load(data_dir)
    data = build(v, pt, knots_from(v))
    base = Model(data, "homog", False, visits, misclass, g)
    r0 = _min(base.f, base.start(v, pt))
    prev = {nm: r0.x[i] for nm, i in base.ix.items()}
    model = Model(data, het, trig, visits, misclass, g)
    if model.trig and het != "homog":
        # intermediate stage: homogeneous patients with urgent visits (one atom: five times cheaper per step)
        mid = Model(data, "homog", True, visits, misclass, g)
        r1 = _min(mid.f, mid.start(v, pt, prev))
        prev.update({nm: r1.x[i] for nm, i in mid.ix.items()})
    if het == "homog" and not model.trig and not fix:
        th, res = r0.x, r0
    else:
        th0 = model.start(v, pt, prev)
        fix = dict(fix or {})
        free = np.array([i for i, nm in enumerate(model.names) if nm not in fix], int)
        full = th0.copy()
        for nm, val in fix.items():
            full[model.ix[nm]] = val

        def ff(zf):
            t_ = full.copy(); t_[free] = zf
            val, gr = model.f(t_)
            return val, gr[free]
        res = _min(ff, th0[free] if x0 is None else np.asarray(x0, float))
        th = full.copy(); th[free] = res.x
    out = model.report(th)
    if return_model:
        return out, model, res, th
    return out


def estimate(data_dir):
    return fit(data_dir, "npmle", True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    res = estimate(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(res, fh)


if __name__ == "__main__":
    main()
