"""Prototype estimators for the balking task (observable queue length: no ghosts)."""
import numpy as np
from numba import njit

import os
DT = float(os.environ.get("DT", "0.25"))
ZMAX = 40


def build(rec, T_open, c, days, true_count=False, rosters=None):
    """Per-step exposure T[s, z] and joins m[s, z]; z = 0 free server, z = 1 + N waiting (N = displayed)."""
    nst = int(round(T_open / DT))
    S = days * nst
    Tm = np.zeros((S, ZMAX + 2))
    Mm = np.zeros((S, ZMAX + 2))
    starts = np.arange(days) * nst
    for d in range(days):
        r = rec[rec[:, 0] == d]
        join, call, end = r[:, 2], r[:, 3], r[:, 4]
        served = r[:, 5] == 1
        ev = []
        dls = r[:, 6]
        for j, cl, e, sv, dl in zip(join, call, end, served, dls):
            ev.append((j, 0, 1))        # outstanding +1
            ev.append((min(cl, dl) if (true_count and not sv) else cl, 1, -1))
            if sv:
                ev.append((cl, 2, 1))   # in service +1
                ev.append((e, 3, -1))
        ev.sort(key=lambda x: (x[0], x[1]))
        out = 0
        ins = 0
        t_prev = 0.0
        jt = np.sort(join)
        # state before each join: we record joins separately
        k = 0
        base = d * nst

        ro = rosters[d] if rosters is not None else [(0.0, c)]

        def zstate(out, ins, t):
            cc = ro[0][1]
            for (st, cv) in ro:
                if st <= t:
                    cc = cv
            if ins < cc:
                return 0
            return min(1 + out, ZMAX + 1)

        if rosters is not None:
            for (st, cv) in ro[1:]:
                ev.append((st, -1, 0))
            ev.sort(key=lambda x: (x[0], x[1]))
        for (t, typ, dlt) in ev:
            if t > t_prev and t_prev < T_open:
                a, b = t_prev, min(t, T_open)
                z = zstate(out, ins, 0.5 * (a + b))
                s0, s1 = int(a / DT), int(b / DT)
                if s0 == s1:
                    Tm[base + min(s0, nst - 1), z] += b - a
                else:
                    Tm[base + s0, z] += (s0 + 1) * DT - a
                    for s in range(s0 + 1, min(s1, nst)):
                        Tm[base + s, z] += DT
                    if s1 < nst:
                        Tm[base + s1, z] += b - s1 * DT
            if typ == -1:
                t_prev = max(t_prev, t)
                continue
            if typ == 0 and t < T_open:
                z = zstate(out, ins, t)
                Mm[base + min(int(t / DT), nst - 1), z] += 1
            if typ in (0, 1):
                out += dlt
            else:
                ins += dlt
            t_prev = max(t_prev, t)
        if t_prev < T_open:
            a, b = t_prev, T_open
            z = zstate(out, ins, 0.5 * (a + b))
            s0 = int(a / DT)
            Tm[base + s0, z] += (s0 + 1) * DT - a
            for s in range(s0 + 1, nst):
                Tm[base + s, z] += DT
    return Tm, Mm, starts, nst


def pava_dec(y, w):
    """Weighted isotonic regression, non-increasing."""
    y = list(-np.asarray(y, float))
    w = list(np.asarray(w, float))
    blocks = []
    for yi, wi in zip(y, w):
        blocks.append([yi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            a = blocks.pop()
            b = blocks.pop()
            wt = a[1] + b[1]
            blocks.append([(a[0] * a[1] + b[0] * b[1]) / max(wt, 1e-300), wt, a[2] + b[2]])
    out = []
    for v, _, n in blocks:
        out += [-v] * n
    return np.array(out)


def beta_update(Mm, Tm, lam_bar, beta):
    num = Mm.sum(0)
    den = (Tm * lam_bar[:, None]).sum(0)
    nz = ZMAX + 2
    b = beta.copy()
    y = np.where(den[1:] > 0, num[1:] / np.maximum(den[1:], 1e-300), 0.0)
    w = den[1:]
    # pool empty tail states with the last informative one
    b[1:] = np.clip(pava_dec(y, w + 1e-12), 1e-4, 1.0)
    b[0] = 1.0
    return b


@njit(cache=True)
def fb(logE, P, pi0, starts, nst):
    S, K = logE.shape
    gamma = np.zeros((S, K))
    xi = np.zeros((K, K))
    ll = 0.0
    alpha = np.zeros((nst, K))
    scale = np.zeros(nst)
    e = np.zeros(K)
    a = np.zeros(K)
    be = np.zeros(K)
    bnext = np.zeros(K)
    beta = np.zeros(K)
    for d in range(starts.shape[0]):
        b0 = starts[d]
        for s in range(nst):
            mx = -1e300
            for k in range(K):
                if logE[b0 + s, k] > mx:
                    mx = logE[b0 + s, k]
            for k in range(K):
                e[k] = np.exp(logE[b0 + s, k] - mx)
            sc = 0.0
            for j in range(K):
                if s == 0:
                    v = pi0[j]
                else:
                    v = 0.0
                    for i in range(K):
                        v += alpha[s - 1, i] * P[i, j]
                a[j] = v * e[j]
                sc += a[j]
            for j in range(K):
                alpha[s, j] = a[j] / sc
            scale[s] = sc
            ll += np.log(sc) + mx
        for k in range(K):
            beta[k] = 1.0
            gamma[b0 + nst - 1, k] = alpha[nst - 1, k]
        for s in range(nst - 2, -1, -1):
            mx = -1e300
            for k in range(K):
                if logE[b0 + s + 1, k] > mx:
                    mx = logE[b0 + s + 1, k]
            for k in range(K):
                be[k] = np.exp(logE[b0 + s + 1, k] - mx) * beta[k]
            inv = 1.0 / scale[s + 1]
            for i in range(K):
                v = 0.0
                for j in range(K):
                    t = P[i, j] * be[j]
                    xi[i, j] += alpha[s, i] * t * inv
                    v += t
                bnext[i] = v * inv
            tot = 0.0
            for i in range(K):
                beta[i] = bnext[i]
                tot += alpha[s, i] * beta[i]
            for i in range(K):
                gamma[b0 + s, i] = alpha[s, i] * beta[i] / tot
    return gamma, xi, ll


def fit_hmm(Tm, Mm, starts, nst, K=6, iters=300, tol=1e-7, verbose=False):
    S = Tm.shape[0]
    beta = np.ones(ZMAX + 2)
    M = Mm.sum(1)
    # init levels from local smoothed rate
    tot = M.sum() / max((Tm[:, 0].sum() + 1e-9), 1e-9)
    r = M.sum() / (Tm.sum())
    lam = r * np.exp(np.linspace(-1.2, 1.2, K))
    P = np.full((K, K), 0.02 / (K - 1))
    np.fill_diagonal(P, 0.98)
    pi0 = np.full(K, 1.0 / K)
    llold = -np.inf
    for it in range(iters):
        E = Tm @ beta
        logE = M[:, None] * np.log(lam)[None, :] - E[:, None] * lam[None, :]
        g, xi, ll = fb(logE, P, pi0, starts, nst)
        ll += (Mm * np.log(np.maximum(beta, 1e-300))[None, :]).sum()
        for _ in range(5):
            E = Tm @ beta
            lam = (g * M[:, None]).sum(0) / np.maximum((g * E[:, None]).sum(0), 1e-12)
            lam_bar = g @ lam
            beta = beta_update(Mm, Tm, lam_bar, beta)
        P = xi / xi.sum(1, keepdims=True)
        pi0 = g[starts].mean(0)
        if verbose and it % 20 == 0:
            print(it, ll, np.round(lam, 3))
        if ll - llold < tol * abs(ll):
            break
        llold = ll
    lam_bar = g @ lam
    return dict(lam=lam, P=P, beta=beta, lam_bar=lam_bar, ll=ll, it=it)


def lost(Tm, lam_bar, beta):
    return float((lam_bar[:, None] * Tm * (1.0 - beta)[None, :]).sum())


def fit_const(Tm, Mm):
    lam = Mm[:, 0].sum() / Tm[:, 0].sum()
    lam_bar = np.full(Tm.shape[0], lam)
    beta = beta_update(Mm, Tm, lam_bar, np.ones(ZMAX + 2))
    return dict(beta=beta, lam_bar=lam_bar)


def fit_blocks(Tm, Mm, nst, W_steps, iters=200):
    S = Tm.shape[0]
    blk = (np.arange(S) // W_steps)
    nb = blk.max() + 1
    beta = np.ones(ZMAX + 2)
    M = Mm.sum(1)
    for _ in range(iters):
        E = Tm @ beta
        lb = np.bincount(blk, M, nb) / np.maximum(np.bincount(blk, E, nb), 1e-12)
        lam_bar = lb[blk]
        nb_ = beta_update(Mm, Tm, lam_bar, beta)
        if np.max(np.abs(nb_ - beta)) < 1e-9:
            beta = nb_
            break
        beta = nb_
    E = Tm @ beta
    lb = np.bincount(blk, M, nb) / np.maximum(np.bincount(blk, E, nb), 1e-12)
    return dict(beta=beta, lam_bar=lb[blk])


def fit_smooth(Tm, Mm, starts, nst, h_min, iters=200):
    """EM-style kernel smoother of lambda(t) within each day, alternated with beta."""
    from scipy.ndimage import gaussian_filter1d
    S = Tm.shape[0]
    beta = np.ones(ZMAX + 2)
    M = Mm.sum(1)
    sig = h_min / DT
    for _ in range(iters):
        E = Tm @ beta
        lam_bar = np.zeros(S)
        for b0 in starts:
            num = gaussian_filter1d(M[b0:b0 + nst], sig, mode="nearest")
            den = gaussian_filter1d(E[b0:b0 + nst], sig, mode="nearest")
            lam_bar[b0:b0 + nst] = num / np.maximum(den, 1e-9)
        nb_ = beta_update(Mm, Tm, lam_bar, beta)
        if np.max(np.abs(nb_ - beta)) < 1e-9:
            beta = nb_
            break
        beta = nb_
    return dict(beta=beta, lam_bar=lam_bar)


# ---------------------------------------------------------------- direct maximisation (L-BFGS, exact gradient)
def _unpack(th, K, NB):
    loglam = th[:K]
    A = th[K:K + K * K].reshape(K, K)
    rho = th[K + K * K:K + K * K + K]
    bt = th[K + K * K + K:]
    P = np.exp(A - A.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    pi0 = np.exp(rho - rho.max()); pi0 /= pi0.sum()
    # monotone beta: beta[0] = 1 (free), beta[1] = sigmoid(bt0), beta[n+1] = beta[n] * exp(-softplus(bt_n))
    lb = np.zeros(NB)
    lb[1] = -np.logaddexp(0.0, -bt[0])
    for n in range(2, NB):
        lb[n] = lb[n - 1] - np.logaddexp(0.0, bt[n - 1])
    return np.exp(loglam), P, pi0, lb


def negll_grad(th, Tm, Mm, starts, nst, K):
    NB = Tm.shape[1]
    lam, P, pi0, lb = _unpack(th, K, NB)
    beta = np.exp(lb)
    M = Mm.sum(1)
    E = Tm @ beta
    logE = M[:, None] * np.log(lam)[None, :] - E[:, None] * lam[None, :]
    g, xi, ll = fb(logE, P, pi0, starts, nst)
    ll += (Mm * lb[None, :]).sum()
    gr = np.zeros_like(th)
    gr[:K] = (g * M[:, None]).sum(0) - lam * (g * E[:, None]).sum(0)
    gr[K:K + K * K] = (xi - P * xi.sum(1, keepdims=True)).ravel()
    g0 = g[starts].sum(0)
    gr[K + K * K:K + K * K + K] = g0 - pi0 * g0.sum()
    lam_bar = g @ lam
    dlb = Mm.sum(0) - beta * (Tm * lam_bar[:, None]).sum(0)      # d ll / d log beta_n
    # chain rule: lb[n] = sum of terms; dlb/dbt
    cum = np.cumsum(dlb[::-1])[::-1]                               # sum_{m>=n} dlb[m]
    bt = th[K + K * K + K:]
    gb = np.zeros(NB - 1)
    gb[0] = cum[1] * (1.0 / (1.0 + np.exp(bt[0])))                 # d(-softplus(-x))/dx = sigmoid(-x)
    for n in range(2, NB):
        gb[n - 1] = cum[n] * (-1.0 / (1.0 + np.exp(-bt[n - 1])))   # d(-softplus(x))/dx = -sigmoid(x)
    gr[K + K * K + K:] = gb
    return -ll, -gr


def pack_from(fitd, K, NB):
    lam, P, beta = fitd["lam"], fitd["P"], np.clip(fitd["beta"], 1e-6, 1.0)
    th = np.zeros(K + K * K + K + NB - 1)
    th[:K] = np.log(lam)
    th[K:K + K * K] = np.log(np.maximum(P, 1e-12)).ravel()
    th[K + K * K:K + K * K + K] = 0.0
    b1 = min(max(beta[1], 1e-6), 1 - 1e-6)
    th[K + K * K + K] = np.log(b1 / (1 - b1))
    for n in range(2, NB):
        d = max(np.log(beta[n - 1]) - np.log(beta[n]), 1e-6)      # = softplus(bt)
        th[K + K * K + K + n - 1] = np.log(np.expm1(min(d, 30.0)) + 1e-12)
    return th


def fit_lbfgs(Tm, Mm, starts, nst, K=5, em_iters=60, maxiter=3000):
    from scipy.optimize import minimize
    f0 = fit_hmm(Tm, Mm, starts, nst, K=K, iters=em_iters)
    NB = Tm.shape[1]
    th = pack_from(f0, K, NB)
    r = minimize(negll_grad, th, args=(Tm, Mm, starts, nst, K), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, maxcor=30, ftol=1e-13, gtol=1e-7))
    lam, P, pi0, lb = _unpack(r.x, K, NB)
    beta = np.exp(lb)
    M = Mm.sum(1)
    E = Tm @ beta
    logE = M[:, None] * np.log(lam)[None, :] - E[:, None] * lam[None, :]
    g, xi, ll = fb(logE, P, pi0, starts, nst)
    return dict(lam=lam, P=P, beta=beta, lam_bar=g @ lam, ll=-r.fun, it=r.nit, em_ll=f0["ll"], msg=r.message)
