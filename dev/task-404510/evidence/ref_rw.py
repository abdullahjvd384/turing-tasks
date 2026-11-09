"""Reference estimator for masked-aftershock-triggering.

Stochastic EM (Celeux and Diebolt 1985) over the complete catalog: the recorded events plus the events the
short-term incompleteness hid, every event's parent (background or an earlier event), and the forcing level.

  1. Incompleteness constants. The recorded catalog contains no event below the masking threshold of an earlier
     recorded event, so (delta, kappa) lie in the feasible set delta >= dm_L - kappa log10(dt) over all pairs (the
     sharp lower edge of the magnitudes after large events). On a kappa grid we take the smallest feasible delta and
     choose the kappa that maximises the masked mass (the thinned-likelihood maximiser on the feasible boundary).
  2. The masked region {(t, m): m < h(t)} is partitioned into time bins (log-spaced after every recorded event whose
     masking lasts at least DMIN days), each with the recorded maskers active in it.
  3. Each sweep: (a) Gibbs relabel of every event's parent; (b) the hidden events without children are dropped and
     redrawn exactly: given everything else they form a Poisson process on the masked region with intensity
     lambda(t) f(m) exp(-K exp(alpha m) G(T - t)) (lambda from the background level and every remaining event),
     sampled per (bin, component) by inverse-CDF times and thinning on the exact threshold; (c) the level: a Markov
     jump process on a 40-point log grid of rates, cells of 0.5 day, forward filtering and backward sampling (Carter
     and Kohn 1994) of the background counts, switching probability bounded by the stated persistence; (d) M-step:
     K and alpha (profile), c and p (exact complete-data likelihood with censoring at the end of the record), beta.
  4. The estimate averages the second half of the sweeps; two chains (one per CPU) are pooled.
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from numba import njit
from scipy.optimize import minimize, minimize_scalar

TT = 100.0          # triggering horizon (days)
MMAX = 5.0          # largest relative magnitude (M 7.0)
M0 = 2.0
TAU_MIN = 20.0      # level persistence bound (days)
W_LEV = 0.5         # level cell (days)
S_LEV = 40
DMIN = 1e-4         # shortest masking window that is binned (days)
S0 = 1e-5           # first log bin edge after a masker (days)
PER_DEC = 3         # log bins per decade (bins only bound the proposal; the threshold is exact)
MAXW = 0.25         # largest bin width (days)
SMALL_D = 1e-2      # maskers with shorter windows get a single bin
N_SWEEP = int(os.environ.get("ETAS_SWEEPS", "200"))
N_PILOT = 25
TIME_GUARD = float(os.environ.get("ETAS_GUARD", "480"))


# ----------------------------------------------------------------------------------------------- kernel
@njit(cache=True)
def _Z(c, p):
    return 1.0 - (1.0 + TT / c) ** (1.0 - p)


@njit(cache=True)
def _G(s, c, p, z):
    if s <= 0.0:
        return 0.0
    if s >= TT:
        return 1.0
    return (1.0 - (1.0 + s / c) ** (1.0 - p)) / z


@njit(cache=True)
def _Ginv(u, c, p, z):
    return c * ((1.0 - u * z) ** (1.0 / (1.0 - p)) - 1.0)


# ----------------------------------------------------------------------------------------------- sweeps
@njit(cache=True)
def seed_rng(s):
    np.random.seed(s)


@njit(cache=True)
def relabel(t, m, rate, K, alpha, c, p, par):
    n = t.size
    z = _Z(c, p)
    A = (p - 1.0) / (c * z)
    w = np.empty(n)
    lp = np.empty(n)
    for l in range(n):
        lp[l] = math.log(K * A) + alpha * m[l]
    ic = 1.0 / c
    start = 0
    ncell = rate.size
    for k in range(n):
        while t[k] - t[start] > TT:
            start += 1
        ci = int(t[k] / W_LEV)
        if ci >= ncell:
            ci = ncell - 1
        r0 = rate[ci]
        tot = r0
        for l in range(start, k):
            v = math.exp(lp[l] - p * math.log1p((t[k] - t[l]) * ic))
            w[l] = v
            tot += v
        u = np.random.random() * tot
        if u < r0 or k == start:
            par[k] = -1
            continue
        u -= r0
        j = start
        while j < k - 1 and u >= w[j]:
            u -= w[j]
            j += 1
        par[k] = j


@njit(cache=True)
def count_children(par, n):
    nc = np.zeros(n, np.int64)
    for k in range(par.size):
        if par[k] >= 0:
            nc[par[k]] += 1
    return nc


@njit(cache=True)
def visible_core(par, isU):
    """Recorded events and the hidden events with at least one recorded descendant (parents are earlier)."""
    n = par.size
    vis = np.empty(n, np.bool_)
    for k in range(n):
        vis[k] = not isU[k]
    for k in range(n - 1, -1, -1):
        if vis[k] and par[k] >= 0:
            vis[par[k]] = True
    return vis


@njit(cache=True)
def _h_at(x, mk_lo, mk_hi, mk_idx, tM, mM, delta, kappa):
    h = -1.0
    for q in range(mk_lo, mk_hi):
        L = mk_idx[q]
        d = x - tM[L]
        if d < 0.0:
            continue
        if d <= 1e-12:
            hl = mM[L]
        else:
            hl = mM[L] - delta - kappa * math.log10(d)
            if hl > mM[L]:
                hl = mM[L]
        if hl > h:
            h = hl
    return h


@njit(cache=True)
def leaves(t, m, rate, K, alpha, c, p, beta, T, bA, bB, bH, mk_ptr, mk_idx, tM, mM, delta, kappa,
           out_t, out_m, out_par):
    """Draw the invisible sub-cascades (hidden events without recorded descendants) given the visible core.

    Given the recorded events and the hidden events that have a recorded descendant (with their parents), the
    invisible sub-cascades form a Poisson cluster process: roots on the masked region with intensity
    lambda(t) f(m), each kept with probability P(its whole cascade is hidden). Returns how many events were
    written; out_par >= 0 indexes t, -1 is background, <= -2 encodes another new event (-2 - j)."""
    n = t.size
    z = _Z(c, p)
    eb = 1.0 - math.exp(-beta * MMAX)
    ct = np.empty(2000)
    cmg = np.empty(2000)
    cpar = np.empty(2000, np.int64)
    ncell = rate.size
    lo = 0
    hi = 0
    nout = 0
    wbuf = np.empty(n + 1)
    prod = np.empty(n)
    for l in range(n):
        prod[l] = K * math.exp(alpha * m[l])
    for j in range(bA.size):
        x0 = bA[j]
        x1 = bB[j]
        hmax = bH[j]
        if hmax <= 0.0:
            continue
        FH = (1.0 - math.exp(-beta * hmax)) / eb
        while lo < n and t[lo] < x1 - TT:
            lo += 1
        while hi < n and t[hi] < x1:
            hi += 1
        ci = int(0.5 * (x0 + x1) / W_LEV)
        if ci >= ncell:
            ci = ncell - 1
        wb = rate[ci] * (x1 - x0) * FH
        tot = wb
        for l in range(lo, hi):
            a = x0 - t[l]
            if a < 0.0:
                a = 0.0
            b = x1 - t[l]
            v = prod[l] * (_G(b, c, p, z) - _G(a, c, p, z)) * FH
            wbuf[l - lo] = v
            tot += v
        if tot <= 0.0:
            continue
        nn = np.random.poisson(tot)
        for q in range(nn):
            u = np.random.random() * tot
            comp = -1
            if u >= wb:
                u -= wb
                comp = lo
                while comp < hi - 1 and u >= wbuf[comp - lo]:
                    u -= wbuf[comp - lo]
                    comp += 1
            if comp < 0:
                x = x0 + np.random.random() * (x1 - x0)
            else:
                a = x0 - t[comp]
                if a < 0.0:
                    a = 0.0
                b = x1 - t[comp]
                ga = _G(a, c, p, z)
                gb = _G(b, c, p, z)
                x = t[comp] + _Ginv(ga + np.random.random() * (gb - ga), c, p, z)
                if x < x0:
                    x = x0
                if x > x1:
                    x = x1
            mm = -math.log(1.0 - np.random.random() * (1.0 - math.exp(-beta * hmax))) / beta
            hx = _h_at(x, mk_ptr[j], mk_ptr[j + 1], mk_idx, tM, mM, delta, kappa)
            if mm >= hx:
                continue
            # the root's whole cascade must stay hidden (an invisible sub-cascade); simulate it forward
            # and keep the cluster only if no descendant would have been recorded (exact rejection)
            ct[0] = x
            cmg[0] = mm
            cpar[0] = -1
            ncl = 1
            head = 0
            ok = True
            while head < ncl and ok:
                rem = T - ct[head]
                if rem > TT:
                    rem = TT
                if rem > 0.0:
                    gr = _G(rem, c, p, z)
                    nk = np.random.poisson(K * math.exp(alpha * cmg[head]) * gr)
                    for _ in range(nk):
                        if ncl >= ct.size:
                            ok = False
                            break
                        y = ct[head] + _Ginv(np.random.random() * gr, c, p, z)
                        my = -math.log(1.0 - np.random.random() * eb) / beta
                        jb = np.searchsorted(bB, y)
                        if jb >= bA.size or bA[jb] > y:
                            ok = False
                            break
                        if my >= _h_at(y, mk_ptr[jb], mk_ptr[jb + 1], mk_idx, tM, mM, delta, kappa):
                            ok = False
                            break
                        ct[ncl] = y
                        cmg[ncl] = my
                        cpar[ncl] = head
                        ncl += 1
                head += 1
            if not ok or nout + ncl > out_t.size:
                continue
            for r in range(ncl):
                out_t[nout + r] = ct[r]
                out_m[nout + r] = cmg[r]
                if r == 0:
                    out_par[nout] = comp                       # index in t, or -1 (background)
                else:
                    out_par[nout + r] = -2 - (nout + cpar[r])  # another new event
            nout += ncl
    return nout


@njit(cache=True)
def ffbs(y, clen, grid, pi, q, w):
    """Forward filtering, backward sampling of the level on a log grid. Transitions per cell: stay, a step to a
    neighbouring grid value (probability w, split between the two neighbours; reflecting ends), or a fresh value
    drawn from pi (probability q)."""
    C = y.size
    S = grid.size
    fw = np.empty((C, S))
    prev = pi.copy()
    le = np.empty(S)
    pr = np.empty(S)
    stay = 1.0 - q - w
    for c in range(C):
        tot = 0.0
        lmax = -1e300
        for s in range(S):
            mu = grid[s] * clen[c]
            le[s] = y[c] * math.log(mu) - mu
            if le[s] > lmax:
                lmax = le[s]
        for s in range(S):
            if c == 0:
                v = pi[s]
            else:
                lo = prev[s - 1] if s > 0 else prev[s]
                hi = prev[s + 1] if s < S - 1 else prev[s]
                v = stay * prev[s] + 0.5 * w * (lo + hi) + q * pi[s]
            v *= math.exp(le[s] - lmax)
            fw[c, s] = v
            tot += v
        for s in range(S):
            fw[c, s] /= tot
            prev[s] = fw[c, s]
    st = np.empty(C, np.int64)
    u = np.random.random()
    s = 0
    acc = fw[C - 1, 0]
    while acc < u and s < S - 1:
        s += 1
        acc += fw[C - 1, s]
    st[C - 1] = s
    for c in range(C - 2, -1, -1):
        nxt = st[c + 1]
        tot = 0.0
        for s2 in range(S):
            tr = q * pi[nxt]
            if s2 == nxt:
                tr += stay
            if s2 == nxt - 1 or s2 == nxt + 1:
                tr += 0.5 * w
            if (s2 == 0 and nxt == 0) or (s2 == S - 1 and nxt == S - 1):
                tr += 0.5 * w                      # reflecting end
            v = fw[c, s2] * tr
            pr[s2] = v
            tot += v
        u = np.random.random() * tot
        s2 = 0
        acc = pr[0]
        while acc < u and s2 < S - 1:
            s2 += 1
            acc += pr[s2]
        st[c] = s2
    return st


@njit(cache=True)
def cp_nll(x, delays, mpar_exp, rem):
    c = math.exp(x[0])
    p = 1.0 + math.exp(x[1])
    z = _Z(c, p)
    lA = math.log((p - 1.0) / (c * z))
    s = 0.0
    for d in delays:
        s += lA - p * math.log1p(d / c)
    comp = 0.0
    for i in range(rem.size):
        comp += mpar_exp[i] * _G(rem[i], c, p, z)
    return -(s - comp)


@njit(cache=True)
def delta_min(tR, mR, big, kgrid, round_tol):
    """Smallest feasible delta for each kappa: max over (masker L, later event k) of dm - kappa log10(dt)."""
    out = np.full(kgrid.size, -1e9)
    n = tR.size
    for L in big:
        for k in range(L + 1, n):
            d = tR[k] - tR[L]
            if d > TT:
                break
            dm = mR[L] - mR[k] - round_tol
            if dm <= 0.0 or d <= 1e-6:
                continue
            x = math.log10(d)
            for i in range(kgrid.size):
                v = dm - kgrid[i] * x
                if v > out[i]:
                    out[i] = v
    return out


# ----------------------------------------------------------------------------------------------- helpers
def gr_cdf(h, beta):
    return (1.0 - np.exp(-beta * np.clip(h, 0.0, MMAX))) / (1.0 - math.exp(-beta * MMAX))


def beta_mle(m):
    mbar = float(np.mean(m))

    def f(b):
        return 1.0 / b - MMAX * math.exp(-b * MMAX) / (1.0 - math.exp(-b * MMAX)) - mbar
    lo, hi = 0.3, 6.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@njit(cache=True)
def masked_mass(tR, mR, delta, kappa, K, alpha, c, p, beta):
    """Thinned-model masked mass of the maskers' own aftershocks (criterion for kappa)."""
    z = _Z(c, p)
    eb = 1.0 - math.exp(-beta * MMAX)
    tot = 0.0
    for i in range(mR.size):
        mL = mR[i]
        dL = 10.0 ** ((mL - delta) / kappa)
        if dL < DMIN:
            continue
        if dL > TT:
            dL = TT
        ls0 = math.log(S0 * 0.1)
        ls1 = math.log(dL)
        prevs = 0.0
        prevG = 0.0
        for q in range(41):
            s = math.exp(ls0 + (ls1 - ls0) * q / 40.0)
            Gs = _G(s, c, p, z)
            mid = 0.5 * (s + prevs)
            h = mL - delta - kappa * math.log10(mid)
            if h > mL:
                h = mL
            if h > 0.0:
                if h > MMAX:
                    h = MMAX
                tot += K * math.exp(alpha * mL) * (Gs - prevG) * (1.0 - math.exp(-beta * h)) / eb
            prevs = s
            prevG = Gs
    return tot


def estimate_stai(tR, mR, K, alpha, c, p, beta):
    kgrid = np.round(np.arange(0.40, 1.2001, 0.0025), 5)
    big = np.where(mR >= 1.5)[0].astype(np.int64)
    dmin = delta_min(tR, mR, big, kgrid, 0.01)
    best = None
    for kap, dl in zip(kgrid, dmin):
        if dl < 2.0 or dl > 7.0:
            continue
        mm = masked_mass(tR, mR, dl, kap, K, alpha, c, p, beta)
        if best is None or mm > best[0]:
            best = (mm, dl, kap)
    if best is None:
        return 4.5, 0.75
    return float(best[1]), float(best[2])


def build_bins(tR, mR, delta, kappa, T):
    D = 10.0 ** ((mR - delta) / kappa)
    sel = np.where(D >= DMIN)[0]
    tM = tR[sel].copy()
    mM = mR[sel].copy()
    DM = np.minimum(D[sel], np.maximum(T - tM, 0.0))
    pts = [tM, np.minimum(tM + DM, T)]
    for t0, d in zip(tM, DM):
        if d <= 0 or d < SMALL_D:
            continue                      # short windows: one bin (its bound is the masker's magnitude)
        nd = max(1, int(math.ceil(PER_DEC * math.log10(max(d, S0 * 1.0001) / S0))))
        s = S0 * 10.0 ** (np.arange(nd + 1) / PER_DEC)
        s = s[s < d]
        if s.size >= 1:
            gaps = np.diff(np.concatenate([s, [d]]))
            extra = []
            for a, g in zip(s, gaps):
                if g > MAXW:
                    k = int(math.ceil(g / MAXW))
                    extra.append(a + g * np.arange(1, k) / k)
            if extra:
                s = np.concatenate([s] + extra)
        pts.append(t0 + s)
    P = np.unique(np.concatenate(pts))
    P = P[(P >= 0.0) & (P <= T)]
    mid = 0.5 * (P[1:] + P[:-1])
    a, b = P[:-1], P[1:]
    order = np.argsort(tM)
    tM, mM, DM = tM[order], mM[order], DM[order]
    ends = tM + DM
    dmax = float(DM.max()) if DM.size else 0.0
    ptr, idx, keep, hmax = _assign(mid, a, tM, mM, ends, dmax, delta, kappa)
    keep = keep.astype(bool)
    return dict(a=a[keep].copy(), b=b[keep].copy(), h=hmax[keep].copy(),
                ptr=ptr, idx=idx, tM=tM, mM=mM)


@njit(cache=True)
def _assign(mid, a, tM, mM, ends, dmax, delta, kappa):
    nb = mid.size
    keep = np.zeros(nb, np.int64)
    hmax = np.zeros(nb)
    cnt = 0
    tmp_ptr = np.zeros(nb + 1, np.int64)
    lst = np.empty(nb * 4 + 16, np.int64)
    lo = 0
    nkept = 0
    for j in range(nb):
        x = mid[j]
        while lo < tM.size and tM[lo] < x - dmax:
            lo += 1
        hh = -1.0
        start_cnt = cnt
        q = lo
        while q < tM.size and tM[q] <= x:
            if ends[q] >= x:
                d = a[j] - tM[q]
                if d <= 1e-12:
                    hl = mM[q]
                else:
                    hl = mM[q] - delta - kappa * math.log10(d)
                    if hl > mM[q]:
                        hl = mM[q]
                if hl > 0.0:
                    if cnt >= lst.size:
                        new = np.empty(lst.size * 2, np.int64)
                        new[:lst.size] = lst
                        lst = new
                    lst[cnt] = q
                    cnt += 1
                    if hl > hh:
                        hh = hl
            q += 1
        if hh > 0.0:
            keep[j] = 1
            hmax[j] = hh
            tmp_ptr[nkept + 1] = cnt
            nkept += 1
        else:
            cnt = start_cnt
    return tmp_ptr[:nkept + 1].copy(), lst[:cnt].copy(), keep, hmax


# ----------------------------------------------------------------------------------------------- chain
def run_chain(tR, mR, T, seed, deadline, freeze=None):
    rng = np.random.default_rng(seed)
    seed_rng(seed)
    nR = tR.size
    ncell = int(math.ceil(T / W_LEV))
    clen = np.minimum(W_LEV, T - np.arange(ncell) * W_LEV)
    beta = beta_mle(mR[mR >= 1.0] - 1.0) if np.sum(mR >= 1.0) > 50 else beta_mle(mR)
    K, alpha, c, p = 0.1, 1.5, 0.01, 1.3
    K = 0.5 / (beta / max(beta - alpha, 0.2))
    r0 = 0.5 * nR / T
    grid = r0 * np.exp(np.linspace(math.log(0.03), math.log(8.0), S_LEV))
    pi = np.full(S_LEV, 1.0 / S_LEV)
    q = 0.5 * W_LEV / TAU_MIN
    wrw = 0.05
    rate = np.full(ncell, r0)
    t = tR.copy()
    m = mR.copy()
    isU = np.zeros(nR, bool)
    par = np.full(nR, -1, np.int64)
    bins = None
    delta = kappa = None
    keep_stats = []
    n_total = N_PILOT + N_SWEEP
    out_t = np.empty(400000)
    out_m = np.empty(400000)
    out_p = np.empty(400000, np.int64)
    if freeze is not None and "init" in freeze:
        t, m, isU, par = (np.ascontiguousarray(x) for x in freeze["init"])
    PROF = {}
    def _tk(name, t0):
        PROF[name] = PROF.get(name, 0.0) + time.time() - t0
        return time.time()
    for sweep in range(n_total):
        _t = time.time()
        if time.time() > deadline and sweep > N_PILOT + 40:
            break
        relabel(t, m, rate, K, alpha, c, p, par)
        _t = _tk('relabel', _t)
        n = t.size
        nc = count_children(par, n)
        if sweep == N_PILOT and freeze is None:
            delta, kappa = estimate_stai(tR, mR, K, alpha, c, p, beta)
            bins = build_bins(tR, mR, delta, kappa, T)
            _t = _tk('stai_bins', _t)
        if bins is not None:
            # drop the invisible hidden events (no recorded descendant); the visible core stays
            keep = visible_core(par, isU)
            if not keep.all():
                newidx = np.cumsum(keep) - 1
                par = np.where(par >= 0, newidx[np.maximum(par, 0)], -1)[keep]
                t, m, isU = t[keep], m[keep], isU[keep]
            nn = leaves(t, m, rate, K, alpha, c, p, beta, T, bins["a"], bins["b"], bins["h"], bins["ptr"],
                        bins["idx"], bins["tM"], bins["mM"], delta, kappa, out_t, out_m, out_p)
            if nn:
                n0 = t.size
                op = out_p[:nn]
                op = np.where(op <= -2, n0 + (-2 - op), op)
                t_all = np.concatenate([t, out_t[:nn]])
                m_all = np.concatenate([m, out_m[:nn]])
                u_all = np.concatenate([isU, np.ones(nn, bool)])
                p_all = np.concatenate([par, op])
                order = np.argsort(t_all, kind="stable")
                inv = np.empty_like(order)
                inv[order] = np.arange(order.size)
                p_all = np.where(p_all >= 0, inv[np.maximum(p_all, 0)], -1)
                t, m, isU, par = t_all[order], m_all[order], u_all[order], p_all[order]
        _t = _tk('leaves', _t)
        n = t.size
        nc = count_children(par, n)
        if freeze is not None:
            K, alpha, c, p, beta = freeze["K"], freeze["alpha"], freeze["c"], freeze["p"], freeze["beta"]
            rate = np.full(ncell, freeze["mu0"])
            if sweep == 0:
                delta, kappa = freeze["delta"], freeze["kappa"]
                bins = build_bins(tR, mR, delta, kappa, T)
            keep_stats.append((alpha, beta / math.log(10.0), p, float(np.mean(par >= 0)), float(isU.sum()),
                               c, K, delta, kappa))
            if os.environ.get('ETAS_TRACE') and sweep % 10 == 0:
                print('TRACE', sweep, float(np.mean(par >= 0)), int(isU.sum()), file=sys.stderr)
            continue
        # M-step
        beta = beta_mle(m)
        rem = np.minimum(T - t, TT)
        z = 1.0 - (1.0 + TT / c) ** (1.0 - p)
        Gl = (1.0 - (1.0 + rem / c) ** (1.0 - p)) / z
        S = float(nc.sum())
        sm = float(np.dot(nc, m))

        def nll_a(a):
            e = np.sum(np.exp(a * m) * Gl)
            Kh = S / e
            return -(S * math.log(Kh) + a * sm - Kh * e)
        alpha = minimize_scalar(nll_a, bounds=(0.2, 3.5), method="bounded", options=dict(xatol=1e-5)).x
        K = S / np.sum(np.exp(alpha * m) * Gl)
        _t = _tk('Malpha', _t)
        ch = np.where(par >= 0)[0]
        delays = t[ch] - t[par[ch]]
        pe = K * np.exp(alpha * m)
        r = minimize(cp_nll, np.array([math.log(c), math.log(p - 1.0)]), args=(delays, pe, rem),
                     method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-5, maxiter=400))
        c = float(min(max(math.exp(r.x[0]), 1e-5), 1.0))
        p = float(min(max(1.0 + math.exp(r.x[1]), 1.001), 3.0))
        _t = _tk('Mcp', _t)
        # level
        bgt = t[par < 0]
        y = np.bincount(np.minimum((bgt / W_LEV).astype(np.int64), ncell - 1), minlength=ncell).astype(float)
        st = ffbs(y, clen, grid, pi, q, wrw)
        rate = grid[st]
        cnt = np.bincount(st, minlength=S_LEV).astype(float)
        pi = (cnt + 0.5) / (cnt.sum() + 0.5 * S_LEV)
        dst = np.abs(np.diff(st))
        wrw = min(max(float(np.sum(dst == 1)) / max(ncell - 1, 1), 1e-3), 0.5)
        q = float(np.sum(dst >= 2)) / max(ncell - 1, 1) / max(1.0 - 3.0 * float(np.mean(pi)), 1e-3)
        q = min(max(q, 1e-4), W_LEV / TAU_MIN)
        _t = _tk('level', _t)
        if bins is not None:
            if os.environ.get('ETAS_TRACE') and sweep % 10 == 0:
                print('TRACE', sweep, round(alpha, 4), round(p, 4), round(q, 4), round(float(np.mean(par >= 0)), 4), int(isU.sum()), round(time.time() - deadline + TIME_GUARD, 1), file=sys.stderr)
            keep_stats.append((alpha, beta / math.log(10.0), p, float(np.mean(par >= 0)), float(isU.sum()),
                               c, K, delta, kappa))
    if os.environ.get('ETAS_DEBUG'):
        print('PROF', {k: round(v, 2) for k, v in PROF.items()}, 'nbins', 0 if bins is None else bins['a'].size, 'n', t.size, file=sys.stderr)
    ks = np.array(keep_stats)
    half = ks[ks.shape[0] // 2:]
    return half.mean(axis=0), ks.shape[0]


def _worker(args):
    tR, mR, T, seed, deadline = args
    return run_chain(tR, mR, T, seed, deadline)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    t0 = time.time()
    cat = np.genfromtxt(os.path.join(a.data_dir, "catalog.csv"), delimiter=",", names=True)
    rec = np.genfromtxt(os.path.join(a.data_dir, "record.csv"), delimiter=",", names=True)
    start, end = float(rec["start"]), float(rec["end"])
    tR = np.ascontiguousarray(cat["time"] - start, float)
    mR = np.ascontiguousarray(cat["magnitude"] - M0, float)
    order = np.argsort(tR, kind="stable")
    tR, mR = tR[order], mR[order]
    T = end - start
    deadline = t0 + TIME_GUARD
    nchain = int(os.environ.get("ETAS_CHAINS", "2"))
    jobs = [(tR, mR, T, 20261108 + 7919 * k, deadline) for k in range(nchain)]
    if nchain > 1:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(nchain) as pool:
            res = pool.map(_worker, jobs)
    else:
        res = [_worker(jobs[0])]
    est = np.mean([r[0] for r in res], axis=0)
    out = dict(alpha=float(est[0]), b_value=float(est[1]), triggered_fraction=float(min(max(est[3], 0.0), 1.0)), missed_events=float(max(est[4], 0.0)))
    with open(a.output, "w") as f:
        json.dump(out, f)
    if os.environ.get("ETAS_DEBUG"):
        print(json.dumps(dict(out, c=float(est[5]), K=float(est[6]), delta=float(est[7]), kappa=float(est[8]),
                              sweeps=[r[1] for r in res], seconds=time.time() - t0)), file=sys.stderr)


if __name__ == "__main__":
    main()
