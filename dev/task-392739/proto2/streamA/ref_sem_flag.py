"""Stream A reference prototype, flagged-importation design: every DETECTED importation is flagged (imported = 1,
a background event: no parent); a detected case with imported = 0 is always the offspring of an earlier infection
(detected or latent); undetected infections (importations or offspring) are latent.
Stochastic EM with data augmentation of the undetected infections.

Complete process: 2K-type linear Hawkes over (age, detected status), B[(i,d),(j,s)] = D[d,s] A[i,j],
D = [[1-pi0, 1-pt], [pi0, pt]], pt = pi1 + (1-pi1) pi0; immigrants of age i at rate L(t) mu_i, detected with pi0.
Serial interval g = gamma(shape 3, mean 6 d) (known). L(t) is a hidden persistent level (form not assumed):
daily piecewise constant, modelled by an HMM on a log grid whose transition mixes a local AR(1) move with a jump
to a fresh draw (covers regime switching and continuous diffusion); its parameters are re-fitted.

One stochastic-EM iteration:
  1. latent undetected infections: for every 0.5-day block, an independence MH move re-draws the block's content
     (number, times, ages) from the undetected-row intensity given all other events (Ogata thinning); the
     acceptance ratio involves every later event's intensity and the compensator outside the block;
  2. branching: every event (detected and latent) gets a parent (an immigrant or an earlier event) sampled
     in proportion to its intensity terms;
  3. M-step: A[i,j] = offspring of age i from age-j parents / kernel mass of age-j parents (both statuses);
     mu from the immigrants given the level; level path drawn by forward-filtering backward-sampling;
  4. caches of every event's intensity are recomputed.
The estimate averages A over the last iterations; rho is its spectral radius.
usage: python ref_sem.py <bench name> [--iters N] [--avg M]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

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
def recompute(td, cd, imp, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l):
    """Detected flagged importation: background term only; detected unflagged: excitation only."""
    out = np.zeros(K)
    e0 = np.zeros(1); c0 = np.zeros(1, np.int64)
    for k in range(td.shape[0]):
        day = min(int(td[k]), Ld.shape[0] - 1)
        bg = Ld[day] * mu[cd[k]] * pi0
        if imp[k] == 1:
            lam_d[k] = bg
            continue
        rows_at(td[k], 1, td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, -1, 0, e0, c0, out)
        lam_d[k] = out[cd[k]] - bg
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
def sweep_latent(T, td, cd, imp, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l):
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
            if imp[k] == 1:
                continue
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
            dl += np.log(nl) - np.log(max(lam_d[k], 1e-300))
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
                    dl += np.log(nl) - np.log(max(lam_l[bb, k], 1e-300))
        if np.log(np.random.random()) < dl:
            acc += 1
            # update caches of later events, then replace the block content
            for k in range(dstart[b], dstart[bl + 1]):
                if imp[k] == 1:
                    continue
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
def branch_counts(T, td, cd, imp, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l, N, E, imm):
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
                if kind == 0 and imp[k] == 1:
                    imm[c, day] += 1.0
                    continue
                u = np.random.random() * lam
                bgv = 0.0 if kind == 0 else Ld[day] * mu[c] * (1.0 - pi0)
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
                if not found and kind == 1:   # rounding: attribute to the background
                    imm[c, day] += 1.0


@njit(cache=False)
def features(T, td, cd, imp, dstart, lt, lc, ln, Dm, Ld, pi0, F, bgw, cc, Ex):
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
                cc[e] = c
                for j in range(K):
                    F[e, j] = 0.0
                if kind == 0:
                    if imp[k] == 1:          # flagged importation: background only
                        bgw[e] = Ld[day] * pi0
                        e += 1
                        continue
                    bgw[e] = 0.0             # unflagged detected case: offspring only
                else:
                    bgw[e] = Ld[day] * (1.0 - pi0)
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


# ------------------------------------------------------------------ driver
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


def run(td, cd, imp, T, pi0, pi1, iters=300, avg=150, seed=0, log=None, fix_level=False, rho0=0.5, pre=20):
    rng = np.random.default_rng(seed); np.random.seed(seed)
    pt = pi1 + (1 - pi1) * pi0
    Dm = np.array([[1 - pi0, 1 - pt], [pi0, pt]])
    nbk = int(np.ceil(T / BW)); nd = int(np.ceil(T))
    dstart = np.searchsorted(td, np.arange(nbk + 1) * BW).astype(np.int64); dstart[-1] = len(td)
    lt = np.zeros((nbk, CAP)); lc = np.zeros((nbk, CAP), np.int64); ln = np.zeros(nbk, np.int64)
    lam_d = np.zeros(len(td)); lam_l = np.zeros((nbk, CAP))
    A0, mu0 = naive_start(td[imp == 0], cd[imp == 0], T, pi0) if (imp == 0).sum() > 10 else naive_start(td, cd, T, pi0)
    A = A0 * rho0 / max(abs(np.linalg.eigvals(A0)))
    mu = np.maximum(np.array([((cd == i) & (imp == 1)).sum() for i in range(K)]) / T / pi0, 1e-3)
    Ld = np.ones(nd)
    N = np.zeros((K, K)); E = np.zeros(K); imm = np.zeros((K, nd))
    acc_A = np.zeros((K, K)); nacc = 0; hist = []
    lvl = None
    t0 = time.time()
    recompute(td, cd, imp, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
    for _ in range(pre):                      # populate the latent infections at the start values
        sweep_latent(T, td, cd, imp, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
    for it in range(iters):
        recompute(td, cd, imp, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
        acc = sweep_latent(T, td, cd, imp, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
        ntot = len(td) + int(ln.sum())
        Fe = np.zeros((ntot, K)); bgw = np.zeros(ntot); cc = np.zeros(ntot, np.int64); Ex = np.zeros(K)
        ne = features(T, td, cd, imp, dstart, lt, lc, ln, Dm, Ld, pi0, Fe, bgw, cc, Ex)
        A = A.copy(); mu = mu.copy()
        mstep(ne, Fe, bgw, cc, Ex, Ld.sum(), A, mu, MSTEP_INNER)
        recompute(td, cd, imp, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
        branch_counts(T, td, cd, imp, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l, N, E, imm)
        cnt = imm.sum(0); m = cnt.sum() / max(Ld.sum(), 1e-9)
        if fix_level:
            lvl = (0, None, None, "fixed")
        else:
            if it % 10 == 0 or lvl is None:
                lvl = fit_level(cnt, m, rng, lvl)
            Ld, _ = ffbs(cnt, m, lvl[1], lvl[2], rng)
            mu = mu * Ld.mean()
            Ld = Ld / Ld.mean()
        rho = max(abs(np.linalg.eigvals(A)))
        hist.append(rho)
        if it >= iters - avg:
            acc_A += A; nacc += 1
        if log and (it % 20 == 0 or it == iters - 1):
            print(f"  it {it:4d} rho {rho:.4f} latent {ln.sum()} acc {acc}/{nbk} lvl {lvl[3]} {time.time()-t0:.0f}s",
                  file=log, flush=True)
    Ahat = acc_A / nacc
    return Ahat, max(abs(np.linalg.eigvals(Ahat))), hist


def run_auto(td, cd, imp, T, pi0, pi1, seed=0, log=None, rho0=0.5, pre=20, burn=30, block=30, tol=0.01, cap=240):
    """Same sampler as run(), faster schedule: one intensity recomputation per iteration (parents are drawn
    before the M-step, while the caches are consistent) and a convergence stop: after `burn` iterations, average
    blocks of `block` iterations and stop when the means of rho over the last two blocks differ by < tol;
    the estimate averages A over those two blocks."""
    rng = np.random.default_rng(seed); np.random.seed(seed)
    pt = pi1 + (1 - pi1) * pi0
    Dm = np.array([[1 - pi0, 1 - pt], [pi0, pt]])
    nbk = int(np.ceil(T / BW)); nd = int(np.ceil(T))
    dstart = np.searchsorted(td, np.arange(nbk + 1) * BW).astype(np.int64); dstart[-1] = len(td)
    lt = np.zeros((nbk, CAP)); lc = np.zeros((nbk, CAP), np.int64); ln = np.zeros(nbk, np.int64)
    lam_d = np.zeros(len(td)); lam_l = np.zeros((nbk, CAP))
    A0, mu0 = naive_start(td[imp == 0], cd[imp == 0], T, pi0) if (imp == 0).sum() > 10 else naive_start(td, cd, T, pi0)
    A = A0 * rho0 / max(abs(np.linalg.eigvals(A0)))
    mu = np.maximum(np.array([((cd == i) & (imp == 1)).sum() for i in range(K)]) / T / pi0, 1e-3)
    Ld = np.ones(nd)
    N = np.zeros((K, K)); E = np.zeros(K); imm = np.zeros((K, nd))
    lvl = None; As = []; hist = []
    t0 = time.time()
    recompute(td, cd, imp, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
    for _ in range(pre):
        sweep_latent(T, td, cd, imp, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
    it = 0
    while True:
        acc = sweep_latent(T, td, cd, imp, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
        branch_counts(T, td, cd, imp, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l, N, E, imm)
        ntot = len(td) + int(ln.sum())
        Fe = np.zeros((ntot, K)); bgw = np.zeros(ntot); cc = np.zeros(ntot, np.int64); Ex = np.zeros(K)
        ne = features(T, td, cd, imp, dstart, lt, lc, ln, Dm, Ld, pi0, Fe, bgw, cc, Ex)
        A = A.copy(); mu = mu.copy()
        mstep(ne, Fe, bgw, cc, Ex, Ld.sum(), A, mu, MSTEP_INNER)
        cnt = imm.sum(0); m = cnt.sum() / max(Ld.sum(), 1e-9)
        if it % 10 == 0 or lvl is None:
            lvl = fit_level(cnt, m, rng, lvl)
        Ld, _ = ffbs(cnt, m, lvl[1], lvl[2], rng)
        mu = mu * Ld.mean(); Ld = Ld / Ld.mean()
        recompute(td, cd, imp, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
        As.append(A.copy()); hist.append(max(abs(np.linalg.eigvals(A))))
        it += 1
        if log and it % 20 == 0:
            print(f"  it {it:4d} rho {hist[-1]:.4f} latent {ln.sum()} acc {acc}/{nbk} {time.time()-t0:.0f}s", file=log, flush=True)
        if it >= burn + 2 * block and (it - burn) % block == 0:
            m1 = np.mean(hist[-2 * block:-block]); m2 = np.mean(hist[-block:])
            if abs(m1 - m2) < tol or it >= cap:
                break
    Ahat = np.mean(As[-2 * block:], axis=0)
    return Ahat, max(abs(np.linalg.eigvals(Ahat))), hist


if __name__ == "__main__":
    name = sys.argv[1]
    iters = int(sys.argv[sys.argv.index("--iters") + 1]) if "--iters" in sys.argv else 300
    avg = int(sys.argv[sys.argv.index("--avg") + 1]) if "--avg" in sys.argv else 150
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
    rho0 = float(sys.argv[sys.argv.index("--rho0") + 1]) if "--rho0" in sys.argv else 0.5
    bench = Path(__file__).resolve().parents[1] / "bench_flag"
    truth = json.loads((bench / "truth.json").read_text())[name]
    z = np.load(bench / f"{name}.npz")
    td = z["time"].astype(float); cd = z["type"].astype(np.int64); imp = z["imported"].astype(np.int64)
    t0 = time.time()
    if "--auto" in sys.argv:
        Ahat, rho, hist = run_auto(td, cd, imp, truth["T"], truth["pi0"], truth["pi1"], seed, log=sys.stdout, rho0=rho0)
        iters, avg = len(hist), 60
    else:
        Ahat, rho, hist = run(td, cd, imp, truth["T"], truth["pi0"], truth["pi1"], iters, avg, seed, log=sys.stdout, rho0=rho0)
    dt = time.time() - t0
    res = dict(name=name, rho_true=truth["rho"], rho_hat=float(rho), err=float(rho - truth["rho"]), seconds=round(dt, 1),
               A_hat=np.round(Ahat, 4).tolist(), A_true=truth["A"], iters=iters, avg=avg, seed=seed, rho0=rho0,
               spread_last=[float(min(hist[-avg:])), float(max(hist[-avg:]))])
    print(json.dumps(res), flush=True)
