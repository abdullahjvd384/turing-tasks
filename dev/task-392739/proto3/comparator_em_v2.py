"""Independent comparator (task 392739, v2): latent-infection stochastic EM.

usage: python comparator.py --data-dir DIR --output FILE.json [--iters 80 --avg 40 --rho0 0.5 --seed 0]

Structurally different from the reference (a frequency-domain second-order likelihood): this method reconstructs the
infections. Every detected case may be an importation or the offspring of an earlier infection; the undetected
infections are imputed block by block (half-day blocks, independence Metropolis-Hastings from the undetected-row
intensity of the six-type process, acceptance with every later infection's intensity and the compensator); every
infection draws its infector or the importation stream in proportion to its intensity terms; the M-step maximises the
complete-data likelihood in (A, mu), concave and separable by infected group. Importations arrive at rate
mu_i V(t) L(t): V the published travel volume, L a hidden level on a 41-point log grid whose transition mixes a local
AR(1) step and a jump to a fresh value (jump rates from 0.005 to 0.25 per day: regimes lasting months down to days;
no form assumed), drawn by forward-filtering backward-sampling from the imputed importations, whose expectation on day d
is proportional to V(d). A is averaged over the last `avg` of `iters` iterations.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numba import njit  # noqa: E402

SHAPE = 3.0
MEAN = 6.0
SCALE = MEAN / SHAPE
W = 40.0                 # kernel support used for intensities (G(40) ~ 2e-7)
BW = 0.5                 # block width (days)
CAP = 48                 # most latent infections in one block
K = 3
MSTEP_INNER = 300


@njit(cache=False)
def gk(s):
    if s <= 0.0:
        return 0.0
    x = s / SCALE
    return x * x * np.exp(-x) / (2.0 * SCALE)


@njit(cache=False)
def Gk(s):
    if s <= 0.0:
        return 0.0
    x = s / SCALE
    return 1.0 - np.exp(-x) * (1.0 + x + 0.5 * x * x)


@njit(cache=False)
def gmax_on(lo, hi):
    """max of g on [lo, hi] (g unimodal, mode at 2*SCALE)."""
    if hi <= 0.0:
        return 0.0
    if lo < 0.0:
        lo = 0.0
    m = 2.0 * SCALE
    if lo <= m <= hi:
        return gk(m)
    return max(gk(lo), gk(hi))


@njit(cache=False)
def rows_at(x, cs, td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, skip_b, pt_n, pt_t, pt_c, out):
    """Intensity of each child age at time x for child status cs (0 undetected / 1 detected), from all events
    with time < x (detected; latent except block skip_b, whose content is replaced by the pt_* list)."""
    day = int(x)
    if day >= Ld.shape[0]:
        day = Ld.shape[0] - 1
    lev = Ld[day]
    bgf = pi0 if cs == 1 else 1.0 - pi0
    for i in range(K):
        out[i] = lev * mu[i] * bgf
    b1 = int(x / BW)
    b0 = int((x - W) / BW)
    if b0 < 0:
        b0 = 0
    nbk = ln.shape[0]
    if b1 >= nbk:
        b1 = nbk - 1
    for b in range(b0, b1 + 1):
        for k in range(dstart[b], dstart[b + 1]):
            s = x - td[k]
            if s <= 0.0:
                break
            if s < W:
                gv = gk(s) * Dm[cs, 1]
                j = cd[k]
                for i in range(K):
                    out[i] += A[i, j] * gv
        if b == skip_b:
            for k in range(pt_n):
                s = x - pt_t[k]
                if s > 0.0 and s < W:
                    gv = gk(s) * Dm[cs, 0]
                    j = pt_c[k]
                    for i in range(K):
                        out[i] += A[i, j] * gv
        else:
            for k in range(ln[b]):
                s = x - lt[b, k]
                if s > 0.0 and s < W:
                    gv = gk(s) * Dm[cs, 0]
                    j = lc[b, k]
                    for i in range(K):
                        out[i] += A[i, j] * gv


@njit(cache=False)
def recompute(td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l):
    out = np.zeros(K)
    e0 = np.zeros(1); c0 = np.zeros(1, np.int64)
    for k in range(td.shape[0]):
        rows_at(td[k], 1, td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, -1, 0, e0, c0, out)
        lam_d[k] = out[cd[k]]
    for b in range(ln.shape[0]):
        for k in range(ln[b]):
            rows_at(lt[b, k], 0, td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, -1, 0, e0, c0, out)
            lam_l[b, k] = out[lc[b, k]]


@njit(cache=False)
def comp_latent(t, j, bend, T, colA, pi0):
    """Compensator of a latent infection (age j) outside the proposal: undetected rows after the block end,
    detected rows after its own time."""
    return colA[j] * ((1.0 - pi0) * (Gk(T - t) - Gk(bend - t)) + pi0 * Gk(T - t))


@njit(cache=False)
def sweep_latent(T, td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l):
    nbk = ln.shape[0]
    out = np.zeros(K)
    pt_t = np.zeros(CAP); pt_c = np.zeros(CAP, np.int64); pt_l = np.zeros(CAP)
    colA = A.sum(axis=0)
    acc = 0
    for b in range(nbk):
        a = b * BW
        bend = min(T, a + BW)
        # ---- proposal: Ogata thinning of the undetected rows on [a, bend), old block content removed
        npt = 0
        x = a
        ok = True
        lev_max = 0.0
        for d in range(int(a), min(int(bend) + 1, Ld.shape[0])):
            lev_max = max(lev_max, Ld[d])
        while True:
            # upper bound of the total undetected-row intensity on [x, bend)
            bound = lev_max * (1.0 - pi0) * mu.sum()
            b0 = max(0, int((x - W) / BW))
            for bb in range(b0, b + 1):
                for k in range(dstart[bb], dstart[bb + 1]):
                    if td[k] >= bend:
                        break
                    bound += Dm[0, 1] * colA[cd[k]] * gmax_on(x - td[k], bend - td[k])
                if bb != b:
                    for k in range(ln[bb]):
                        bound += Dm[0, 0] * colA[lc[bb, k]] * gmax_on(x - lt[bb, k], bend - lt[bb, k])
            for k in range(npt):
                bound += Dm[0, 0] * colA[pt_c[k]] * gmax_on(x - pt_t[k], bend - pt_t[k])
            if bound <= 0.0:
                break
            x = x - np.log(np.random.random()) / bound
            if x >= bend:
                break
            rows_at(x, 0, td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, b, npt, pt_t, pt_c, out)
            tot = out.sum()
            if np.random.random() * bound < tot:
                if npt >= CAP:
                    ok = False
                    break
                u = np.random.random() * tot
                c = 0
                acc_ = out[0]
                while acc_ < u and c < K - 1:
                    c += 1
                    acc_ += out[c]
                pt_t[npt] = x; pt_c[npt] = c; pt_l[npt] = out[c]
                npt += 1
        if not ok:
            continue
        # ---- acceptance: later events' intensities and the compensator outside the proposal
        dl = 0.0
        for k in range(npt):
            dl -= comp_latent(pt_t[k], pt_c[k], bend, T, colA, pi0)
        for k in range(ln[b]):
            dl += comp_latent(lt[b, k], lc[b, k], bend, T, colA, pi0)
        bl = min(nbk - 1, int((bend + W) / BW))
        for k in range(dstart[b], dstart[bl + 1]):
            te = td[k]
            ce = cd[k]
            delta = 0.0
            for m in range(npt):
                s = te - pt_t[m]
                if s > 0.0 and s < W:
                    delta += Dm[1, 0] * A[ce, pt_c[m]] * gk(s)
            for m in range(ln[b]):
                s = te - lt[b, m]
                if s > 0.0 and s < W:
                    delta -= Dm[1, 0] * A[ce, lc[b, m]] * gk(s)
            nl = lam_d[k] + delta
            if nl <= 0.0:
                dl = -1e300
                break
            dl += np.log(nl / lam_d[k])
        if dl > -1e299:
            for bb in range(b + 1, bl + 1):
                for k in range(ln[bb]):
                    te = lt[bb, k]
                    ce = lc[bb, k]
                    delta = 0.0
                    for m in range(npt):
                        s = te - pt_t[m]
                        if s > 0.0 and s < W:
                            delta += Dm[0, 0] * A[ce, pt_c[m]] * gk(s)
                    for m in range(ln[b]):
                        s = te - lt[b, m]
                        if s > 0.0 and s < W:
                            delta -= Dm[0, 0] * A[ce, lc[b, m]] * gk(s)
                    nl = lam_l[bb, k] + delta
                    if nl <= 0.0:
                        dl = -1e300
                        break
                    dl += np.log(nl / lam_l[bb, k])
        if np.log(np.random.random()) < dl:
            acc += 1
            # update caches of later events, then replace the block content
            for k in range(dstart[b], dstart[bl + 1]):
                te = td[k]; ce = cd[k]; delta = 0.0
                for m in range(npt):
                    s = te - pt_t[m]
                    if s > 0.0 and s < W:
                        delta += Dm[1, 0] * A[ce, pt_c[m]] * gk(s)
                for m in range(ln[b]):
                    s = te - lt[b, m]
                    if s > 0.0 and s < W:
                        delta -= Dm[1, 0] * A[ce, lc[b, m]] * gk(s)
                lam_d[k] += delta
            for bb in range(b + 1, bl + 1):
                for k in range(ln[bb]):
                    te = lt[bb, k]; ce = lc[bb, k]; delta = 0.0
                    for m in range(npt):
                        s = te - pt_t[m]
                        if s > 0.0 and s < W:
                            delta += Dm[0, 0] * A[ce, pt_c[m]] * gk(s)
                    for m in range(ln[b]):
                        s = te - lt[b, m]
                        if s > 0.0 and s < W:
                            delta -= Dm[0, 0] * A[ce, lc[b, m]] * gk(s)
                    lam_l[bb, k] += delta
            for k in range(npt):
                lt[b, k] = pt_t[k]; lc[b, k] = pt_c[k]; lam_l[b, k] = pt_l[k]
            ln[b] = npt
    return acc


@njit(cache=False)
def branch_counts(T, td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l, N, E, imm):
    """Sample a parent for every event; offspring counts N[i,j], exposure E[j], immigrants per (age, day)."""
    N[:, :] = 0.0; E[:] = 0.0; imm[:, :] = 0.0
    nbk = ln.shape[0]
    for b in range(nbk):
        # detected events of the block, then latent ones
        for kind in range(2):
            cnt = (dstart[b + 1] - dstart[b]) if kind == 0 else ln[b]
            for q in range(cnt):
                if kind == 0:
                    k = dstart[b] + q; x = td[k]; c = cd[k]; cs = 1; lam = lam_d[k]
                else:
                    x = lt[b, q]; c = lc[b, q]; cs = 0; lam = lam_l[b, q]
                E[c] += Gk(T - x)
                day = min(int(x), Ld.shape[0] - 1)
                u = np.random.random() * lam
                bgv = Ld[day] * mu[c] * (pi0 if cs == 1 else 1.0 - pi0)
                if u < bgv:
                    imm[c, day] += 1.0
                    continue
                u -= bgv
                found = False
                b0 = max(0, int((x - W) / BW))
                for bb in range(b0, b + 1):
                    for k2 in range(dstart[bb], dstart[bb + 1]):
                        s = x - td[k2]
                        if s <= 0.0:
                            break
                        if s < W:
                            v = Dm[cs, 1] * A[c, cd[k2]] * gk(s)
                            if u < v:
                                N[c, cd[k2]] += 1.0; found = True
                                break
                            u -= v
                    if found:
                        break
                    for k2 in range(ln[bb]):
                        s = x - lt[bb, k2]
                        if s > 0.0 and s < W:
                            v = Dm[cs, 0] * A[c, lc[bb, k2]] * gk(s)
                            if u < v:
                                N[c, lc[bb, k2]] += 1.0; found = True
                                break
                            u -= v
                    if found:
                        break
                if not found:            # rounding: attribute to the background
                    imm[c, day] += 1.0


@njit(cache=False)
def features(T, td, cd, dstart, lt, lc, ln, Dm, Ld, pi0, F, bgw, cc, Ex):
    """Per event e: background weight bgw (multiplies mu[c_e]) and S[e, j] = sum over sources of age j of
    D[status_e, status_src] g(t_e - t_src); exposure Ex[j] = sum over events of age j of G(T - t)."""
    Ex[:] = 0.0
    e = 0
    nbk = ln.shape[0]
    for b in range(nbk):
        for kind in range(2):
            cnt = (dstart[b + 1] - dstart[b]) if kind == 0 else ln[b]
            for q in range(cnt):
                if kind == 0:
                    k = dstart[b] + q; x = td[k]; c = cd[k]; cs = 1
                else:
                    x = lt[b, q]; c = lc[b, q]; cs = 0
                Ex[c] += Gk(T - x)
                day = min(int(x), Ld.shape[0] - 1)
                bgw[e] = Ld[day] * (pi0 if cs == 1 else 1.0 - pi0)
                cc[e] = c
                for j in range(K):
                    F[e, j] = 0.0
                b0 = max(0, int((x - W) / BW))
                for bb in range(b0, b + 1):
                    for k2 in range(dstart[bb], dstart[bb + 1]):
                        s = x - td[k2]
                        if s <= 0.0:
                            break
                        if s < W:
                            F[e, cd[k2]] += Dm[cs, 1] * gk(s)
                    for k2 in range(ln[bb]):
                        s = x - lt[bb, k2]
                        if s > 0.0 and s < W:
                            F[e, lc[bb, k2]] += Dm[cs, 0] * gk(s)
                e += 1
    return e


@njit(cache=False)
def mstep(ne, F, bgw, cc, Ex, Lsum, A, mu, inner):
    """Exact complete-data M-step: for each child age i maximise
    sum_e log(mu_i bgw_e + sum_j A_ij F_ej) - mu_i Lsum - sum_j A_ij Ex_j  (concave) by EM fixed-point updates."""
    for it in range(inner):
        numA = np.zeros((K, K)); numm = np.zeros(K)
        for e in range(ne):
            i = cc[e]
            lam = mu[i] * bgw[e]
            for j in range(K):
                lam += A[i, j] * F[e, j]
            if lam <= 0.0:
                continue
            numm[i] += mu[i] * bgw[e] / lam
            for j in range(K):
                numA[i, j] += A[i, j] * F[e, j] / lam
        for i in range(K):
            mu[i] = numm[i] / Lsum
            for j in range(K):
                A[i, j] = numA[i, j] / max(Ex[j], 1e-12)


# ------------------------------------------------------------------ level HMM (form not assumed)
QG = 41
LOGG = np.linspace(-2.5, 2.5, QG)


def trans_matrix(p_jump, phi, sig, wmean, wsd):
    z = LOGG
    loc = np.exp(-0.5 * ((z[None, :] - phi * z[:, None]) / sig) ** 2)
    loc /= loc.sum(1, keepdims=True)
    w = np.exp(-0.5 * ((z - wmean) / wsd) ** 2); w /= w.sum()
    return (1 - p_jump) * loc + p_jump * w[None, :], w


def forward(counts, m, P, w):
    """Poisson emissions counts[d] ~ Poisson(exp(z) * m). Returns log-likelihood and filtered alphas."""
    nd = len(counts); lev = np.exp(LOGG)
    logem = counts[:, None] * np.log(lev[None, :] * m) - lev[None, :] * m
    alpha = np.zeros((nd, QG)); ll = 0.0
    a = w.copy()
    for d in range(nd):
        if d > 0:
            a = alpha[d - 1] @ P
        e = logem[d] - logem[d].max()
        a = a * np.exp(e)
        s = a.sum(); ll += np.log(s) + logem[d].max()
        alpha[d] = a / s
    return ll, alpha


def ffbs(counts, m, P, w, rng):
    ll, alpha = forward(counts, m, P, w)
    nd = len(counts); z = np.zeros(nd, np.int64)
    p = alpha[-1]; z[-1] = rng.choice(QG, p=p / p.sum())
    for d in range(nd - 2, -1, -1):
        p = alpha[d] * P[:, z[d + 1]]
        z[d] = rng.choice(QG, p=p / p.sum())
    return np.exp(LOGG[z]), ll


def fit_level(counts, m, rng, prev):
    best = None
    for pj in (0.005, 0.02, 0.06):
        for phi in (0.97, 0.995):
            for sig in (0.03, 0.08, 0.2):
                P, w = trans_matrix(pj, phi, sig, 0.0, 0.7)
                ll, _ = forward(counts, m, P, w)
                if best is None or ll > best[0]:
                    best = (ll, P, w, (pj, phi, sig))
    return best




def naive_start(td, cd, T, pi0):
    """Rough start: EM of a plain K-type Hawkes on the detected cases, shrunk."""
    n = len(td); mu = np.full(K, n / (K * T)); Ah = np.full((K, K), 0.15)
    lo = np.searchsorted(td, td - W)
    C = np.concatenate([np.full(c - lo[c], c) for c in range(n)]); P = np.concatenate([np.arange(lo[c], c) for c in range(n)])
    s = td[C] - td[P]; x = s / SCALE; gv = x * x * np.exp(-x) / (2 * SCALE)
    comp = 1 - np.exp(-(T - td) / SCALE) * (1 + (T - td) / SCALE + 0.5 * ((T - td) / SCALE) ** 2)
    for _ in range(100):
        lp = Ah[cd[C], cd[P]] * gv; tot = mu[cd].copy(); np.add.at(tot, C, lp)
        wgt = lp / tot[C]; wb = mu[cd] / tot
        mu = np.array([wb[cd == i].sum() / T for i in range(K)])
        num = np.zeros((K, K)); np.add.at(num, (cd[C], cd[P]), wgt)
        Ah = num / np.array([comp[cd == j].sum() for j in range(K)])[None]
    return Ah, mu


def forward_v(counts, mv, P, w):
    lev = np.exp(LOGG)
    mm = mv[:, None] * lev[None, :]
    logem = counts[:, None] * np.log(mm) - mm
    nd = len(counts)
    alpha = np.zeros((nd, QG))
    ll = 0.0
    a = w.copy()
    for d in range(nd):
        if d > 0:
            a = alpha[d - 1] @ P
        e = logem[d] - logem[d].max()
        a = a * np.exp(e)
        s = a.sum()
        ll += np.log(s) + logem[d].max()
        alpha[d] = a / s
    return ll, alpha


def fit_level_v(counts, mv):
    best = None
    for pj in (0.005, 0.03, 0.1, 0.25):          # jump rates per day: regimes lasting months down to days
        for phi in (0.6, 0.9, 0.99):
            for sig in (0.05, 0.15, 0.35):
                P, w = trans_matrix(pj, phi, sig, 0.0, 0.7)
                ll, _ = forward_v(counts, mv, P, w)
                if best is None or ll > best[0]:
                    best = (ll, P, w, (pj, phi, sig))
    return best


def ffbs_v(counts, mv, P, w, rng):
    _, alpha = forward_v(counts, mv, P, w)
    nd = len(counts)
    z = np.zeros(nd, np.int64)
    p = alpha[-1]
    z[-1] = rng.choice(QG, p=p / p.sum())
    for d in range(nd - 2, -1, -1):
        p = alpha[d] * P[:, z[d + 1]]
        z[d] = rng.choice(QG, p=p / p.sum())
    return np.exp(LOGG[z])


def run(td, cd, V, T, pi0, pi1, iters=200, avg=100, seed=0, rho0=0.5, pre=20, log=None):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    pt = pi1 + (1 - pi1) * pi0
    Dm = np.array([[1 - pi0, 1 - pt], [pi0, pt]])
    nbk = int(np.ceil(T / BW))
    nd = int(np.ceil(T))
    V = V[:nd] / V[:nd].mean()
    dstart = np.searchsorted(td, np.arange(nbk + 1) * BW).astype(np.int64)
    dstart[-1] = len(td)
    lt = np.zeros((nbk, CAP))
    lc = np.zeros((nbk, CAP), np.int64)
    ln = np.zeros(nbk, np.int64)
    lam_d = np.zeros(len(td))
    lam_l = np.zeros((nbk, CAP))
    A0, _ = naive_start(td, cd, T, pi0)
    A = A0 * rho0 / max(abs(np.linalg.eigvals(A0)))
    rate = np.array([(cd == i).sum() for i in range(K)]) / T
    mu = np.maximum(rate / pi0 * (1 - rho0), 1e-3)
    L = np.ones(nd)
    Ld = V * L
    N = np.zeros((K, K))
    E = np.zeros(K)
    imm = np.zeros((K, nd))
    acc_A = np.zeros((K, K))
    nacc = 0
    lvl = None
    t0 = time.time()
    recompute(td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
    for _ in range(pre):
        sweep_latent(T, td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
    for it in range(iters):
        recompute(td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
        acc = sweep_latent(T, td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
        ntot = len(td) + int(ln.sum())
        Fe = np.zeros((ntot, K))
        bgw = np.zeros(ntot)
        cc = np.zeros(ntot, np.int64)
        Ex = np.zeros(K)
        ne = features(T, td, cd, dstart, lt, lc, ln, Dm, Ld, pi0, Fe, bgw, cc, Ex)
        A = A.copy()
        mu = mu.copy()
        mstep(ne, Fe, bgw, cc, Ex, Ld.sum(), A, mu, MSTEP_INNER)
        recompute(td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
        branch_counts(T, td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l, N, E, imm)
        cnt = imm.sum(0)
        mv = V * cnt.sum() / max(Ld.sum(), 1e-9)
        if it % 10 == 0 or lvl is None:
            lvl = fit_level_v(cnt, mv)
        L = ffbs_v(cnt, mv, lvl[1], lvl[2], rng)
        mu = mu * L.mean()
        L = L / L.mean()
        Ld = V * L
        rho = max(abs(np.linalg.eigvals(A)))
        if it >= iters - avg:
            acc_A += A
            nacc += 1
        if log and (it % 20 == 0 or it == iters - 1):
            print(f"  it {it:4d} rho {rho:.4f} latent {ln.sum()} acc {acc}/{nbk} lvl {lvl[3]} {time.time() - t0:.0f}s",
                  file=log, flush=True)
    Ahat = acc_A / nacc
    return float(max(abs(np.linalg.eigvals(Ahat))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--avg", type=int, default=40)
    ap.add_argument("--rho0", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    c = pd.read_csv(f"{a.data_dir}/cases.csv")
    V = pd.read_csv(f"{a.data_dir}/travel.csv")["volume"].to_numpy(float)
    s = json.load(open(f"{a.data_dir}/surveillance.json"))
    o = np.argsort(c.onset.to_numpy(float), kind="stable")
    td = c.onset.to_numpy(float)[o]
    cd = c.age_group.to_numpy(np.int64)[o]
    rho = run(td, cd, V, float(s["days"]), float(s["pi_symptom"]), float(s["pi_trace"]), a.iters, a.avg, a.seed, a.rho0,
              log=sys.stderr)
    json.dump({"reproduction_number": rho}, open(a.output, "w"))


if __name__ == "__main__":
    main()
