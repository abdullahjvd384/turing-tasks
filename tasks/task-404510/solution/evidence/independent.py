"""Correct alternative for #404510 ('independent'): the same stated model solved by different machinery, in a
self-contained file (it imports nothing from the reference).

Differences from the reference (solution/estimate.py):
  * forcing level: an 8-state hidden Markov model with FREE rates and a full transition matrix (persistence bound
    on the diagonal), fitted by Baum-Welch on the sampled background counts per 0.5-day cell; the background rate
    used in the next sweep is the posterior-mean rate (the reference: a fixed 40-point log grid, fresh-draw jump
    transitions, a sampled path);
  * hidden events: the invisible sub-cascades are proposed by THINNING each visible event's whole offspring
    process (and the background process) onto the masked region, then simulated forward and kept only if every
    descendant is hidden (the reference: time bins over the masked region with per-bin component masses);
  * masking threshold: looked up directly from the time-sorted maskers (no bin partition);
  * incompleteness constants: kappa chosen by the Monte Carlo masked fraction of the offspring proposals on the
    feasible boundary delta_min(kappa) (the reference: a quadrature of the maskers' own aftershocks);
  * M-step for (c, p): L-BFGS-B on (log c, log(p - 1)); own Gibbs relabel code; 3 chains' worth of seeds, 2 run.
Shared with the reference by necessity: the stated model (ETAS likelihood, truncated Gutenberg-Richter law,
Omori-Utsu kernel with the stated horizon, the stated masking rule) and the stochastic-EM scheme.
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from numba import njit
from scipy.optimize import minimize, minimize_scalar

HORIZON = 100.0
MTOP = 5.0
MBASE = 2.0
CELL = 0.5
NSTATE = 8
PERSIST = 20.0
SWEEPS = int(os.environ.get("IND_SWEEPS", "200"))
PILOT = 25
GUARD = float(os.environ.get("IND_GUARD", "540"))


@njit(cache=True)
def kz(c, p):
    return 1.0 - (1.0 + HORIZON / c) ** (1.0 - p)


@njit(cache=True)
def kcdf(s, c, p, z):
    if s <= 0.0:
        return 0.0
    if s >= HORIZON:
        return 1.0
    return (1.0 - (1.0 + s / c) ** (1.0 - p)) / z


@njit(cache=True)
def kinv(u, c, p, z):
    return c * ((1.0 - u * z) ** (1.0 / (1.0 - p)) - 1.0)


@njit(cache=True)
def nb_seed(s):
    np.random.seed(s)


@njit(cache=True)
def threshold(x, tM, mM, endM, dmax, delta, kappa):
    """Masking threshold at time x from the recorded maskers (sorted by time)."""
    lo = 0
    hi = tM.size
    while lo < hi:
        mid = (lo + hi) // 2
        if tM[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    h = -1.0
    q = lo - 1
    while q >= 0 and x - tM[q] <= dmax:
        if endM[q] >= x:
            d = x - tM[q]
            v = mM[q] if d <= 1e-12 else min(mM[q], mM[q] - delta - kappa * math.log10(d))
            if v > h:
                h = v
        q -= 1
    return h


@njit(cache=True)
def gibbs_parents(t, m, bgrate, K, alpha, c, p, par):
    n = t.size
    z = kz(c, p)
    lk = np.empty(n)
    for i in range(n):
        lk[i] = math.log(K * (p - 1.0) / (c * z)) + alpha * m[i]
    w = np.empty(n)
    j0 = 0
    ncell = bgrate.size
    for k in range(n):
        while t[k] - t[j0] > HORIZON:
            j0 += 1
        b = bgrate[min(int(t[k] / CELL), ncell - 1)]
        s = b
        for l in range(j0, k):
            v = math.exp(lk[l] - p * math.log1p((t[k] - t[l]) / c))
            w[l] = v
            s += v
        r = np.random.random() * s - b
        if r < 0.0 or k == j0:
            par[k] = -1
        else:
            l = j0
            while l < k - 1 and r >= w[l]:
                r -= w[l]
                l += 1
            par[k] = l


@njit(cache=True)
def core_mask(par, hid):
    n = par.size
    keep = np.empty(n, np.bool_)
    for i in range(n):
        keep[i] = not hid[i]
    for i in range(n - 1, -1, -1):
        if keep[i] and par[i] >= 0:
            keep[par[i]] = True
    return keep


@njit(cache=True)
def propose_invisible(t, m, bgrate, K, alpha, c, p, beta, T, tM, mM, endM, dmax, delta, kappa, ot, om, op):
    """Offspring thinning: every potential child of every visible event (and every potential background event)
    is drawn; those that fall in the masked region are cascade roots; a root's cluster is kept iff all of its
    simulated descendants are hidden. Exact for the conditional law of the invisible sub-cascades."""
    z = kz(c, p)
    eb = 1.0 - math.exp(-beta * MTOP)
    n = t.size
    nout = 0
    buf_t = np.empty(3000)
    buf_m = np.empty(3000)
    buf_p = np.empty(3000, np.int64)
    ncell = bgrate.size
    for src in range(-ncell, n):
        if src < 0:
            cell = src + ncell
            a0 = cell * CELL
            a1 = min(T, a0 + CELL)
            if a1 <= a0:
                continue
            npot = np.random.poisson(bgrate[cell] * (a1 - a0))
        else:
            rem = min(T - t[src], HORIZON)
            if rem <= 0.0:
                continue
            gr = kcdf(rem, c, p, z)
            npot = np.random.poisson(K * math.exp(alpha * m[src]) * gr)
        for _ in range(npot):
            if src < 0:
                x = a0 + np.random.random() * (a1 - a0)
            else:
                x = t[src] + kinv(np.random.random() * gr, c, p, z)
            mm = -math.log(1.0 - np.random.random() * eb) / beta
            if mm >= threshold(x, tM, mM, endM, dmax, delta, kappa):
                continue
            buf_t[0] = x
            buf_m[0] = mm
            buf_p[0] = -1
            nb = 1
            head = 0
            good = True
            while head < nb and good:
                r2 = min(T - buf_t[head], HORIZON)
                if r2 > 0.0:
                    g2 = kcdf(r2, c, p, z)
                    nk = np.random.poisson(K * math.exp(alpha * buf_m[head]) * g2)
                    for _k in range(nk):
                        if nb >= buf_t.size:
                            good = False
                            break
                        y = buf_t[head] + kinv(np.random.random() * g2, c, p, z)
                        my = -math.log(1.0 - np.random.random() * eb) / beta
                        if my >= threshold(y, tM, mM, endM, dmax, delta, kappa):
                            good = False
                            break
                        buf_t[nb] = y
                        buf_m[nb] = my
                        buf_p[nb] = head
                        nb += 1
                head += 1
            if not good or nout + nb > ot.size:
                continue
            for r in range(nb):
                ot[nout + r] = buf_t[r]
                om[nout + r] = buf_m[r]
                op[nout + r] = (src if src >= 0 else -1) if r == 0 else -2 - (nout + buf_p[r])
            nout += nb
    return nout


@njit(cache=True)
def feasible_delta(tR, mR, big, kap):
    out = np.full(kap.size, -1e9)
    n = tR.size
    for L in big:
        k = L + 1
        while k < n and tR[k] - tR[L] <= HORIZON:
            dm = mR[L] - mR[k] - 0.01
            d = tR[k] - tR[L]
            if dm > 0.0 and d > 1e-6:
                x = math.log10(d)
                for i in range(kap.size):
                    v = dm - kap[i] * x
                    if v > out[i]:
                        out[i] = v
            k += 1
    return out


@njit(cache=True)
def masked_share(tR, mR, K, alpha, c, p, beta, tM, mM, endM, dmax, delta, kappa, nrep):
    """Monte Carlo expected number of masked offspring of the recorded events (thinned likelihood term)."""
    z = kz(c, p)
    eb = 1.0 - math.exp(-beta * MTOP)
    tot = 0.0
    for L in range(tR.size):
        if mR[L] < 1.0:
            continue
        mu = K * math.exp(alpha * mR[L])
        hits = 0
        for _ in range(nrep):
            x = tR[L] + kinv(np.random.random() * kcdf(HORIZON, c, p, z), c, p, z)
            mm = -math.log(1.0 - np.random.random() * eb) / beta
            if mm < threshold(x, tM, mM, endM, dmax, delta, kappa):
                hits += 1
        tot += mu * hits / nrep
    return tot


def maskers(tR, mR, delta, kappa, T):
    D = 10.0 ** ((mR - delta) / kappa)
    sel = D >= 1e-5
    tM, mM = tR[sel].copy(), mR[sel].copy()
    endM = np.minimum(tM + D[sel], T)
    dmax = float((endM - tM).max()) if tM.size else 0.0
    return tM, mM, endM, dmax


def gr_beta(m):
    mb = float(np.mean(m))
    lo, hi = 0.3, 6.0
    for _ in range(80):
        b = 0.5 * (lo + hi)
        f = 1.0 / b - MTOP * math.exp(-b * MTOP) / (1.0 - math.exp(-b * MTOP)) - mb
        lo, hi = (b, hi) if f > 0 else (lo, b)
    return 0.5 * (lo + hi)


def incompleteness(tR, mR, K, alpha, c, p, beta, T):
    kap = np.round(np.arange(0.40, 1.2001, 0.01), 4)
    big = np.where(mR >= 1.5)[0].astype(np.int64)
    dl = feasible_delta(tR, mR, big, kap)
    best = (-1.0, 4.5, 0.75)
    for k_, d_ in zip(kap, dl):
        if not (2.0 < d_ < 7.0):
            continue
        tM, mM, endM, dmax = maskers(tR, mR, d_, k_, T)
        v = masked_share(tR, mR, K, alpha, c, p, beta, tM, mM, endM, dmax, d_, k_, 60)
        if v > best[0]:
            best = (v, float(d_), float(k_))
    return best[1], best[2]


def hmm_level(y, clen, rates, P, pi0):
    """Baum-Welch step on counts y (scaled forward-backward); returns posterior mean rate and new parameters."""
    C, S = y.size, rates.size
    le = y[:, None] * np.log(rates[None, :] * clen[:, None]) - rates[None, :] * clen[:, None]
    le -= le.max(axis=1, keepdims=True)
    e = np.exp(le)
    a = np.empty((C, S))
    sc = np.empty(C)
    v = pi0 * e[0]
    sc[0] = v.sum()
    a[0] = v / sc[0]
    for i in range(1, C):
        v = (a[i - 1] @ P) * e[i]
        sc[i] = v.sum()
        a[i] = v / sc[i]
    b = np.ones((C, S))
    for i in range(C - 2, -1, -1):
        v = P @ (e[i + 1] * b[i + 1])
        b[i] = v / sc[i + 1]
    g = a * b
    g /= g.sum(axis=1, keepdims=True)
    xi = np.zeros((S, S))
    for i in range(C - 1):
        x = a[i][:, None] * P * (e[i + 1] * b[i + 1])[None, :]
        xi += x / x.sum()
    newP = xi / np.maximum(xi.sum(axis=1, keepdims=True), 1e-300)
    floor = 1.0 - CELL / PERSIST
    for s in range(S):
        if newP[s, s] < floor:
            off = 1.0 - newP[s, s]
            newP[s] *= (1.0 - floor) / max(off, 1e-12)
            newP[s, s] = floor
    newr = np.maximum((g * y[:, None]).sum(axis=0) / np.maximum((g * clen[:, None]).sum(axis=0), 1e-12), 1e-6)
    return g @ rates, newr, newP, g[0]


def chain(tR, mR, T, seed, deadline):
    nb_seed(seed)
    ncell = int(math.ceil(T / CELL))
    clen = np.minimum(CELL, T - np.arange(ncell) * CELL)
    beta = gr_beta(mR)
    alpha, c, p = 1.4, 0.02, 1.25
    K = 0.4 * (beta - alpha) / beta
    base = 0.5 * tR.size / T
    rates = base * np.geomspace(0.2, 4.0, NSTATE)
    P = np.full((NSTATE, NSTATE), 0.02 / (NSTATE - 1))
    np.fill_diagonal(P, 0.98)
    pi0 = np.full(NSTATE, 1.0 / NSTATE)
    bgrate = np.full(ncell, base)
    t, m = tR.copy(), mR.copy()
    hid = np.zeros(t.size, bool)
    par = np.full(t.size, -1, np.int64)
    mk = None
    rec = []
    ot, om, op = np.empty(500000), np.empty(500000), np.empty(500000, np.int64)
    for sw in range(PILOT + SWEEPS):
        if time.time() > deadline and sw > PILOT + 40:
            break
        gibbs_parents(t, m, bgrate, K, alpha, c, p, par)
        if sw == PILOT:
            delta, kappa = incompleteness(tR, mR, K, alpha, c, p, beta, T)
            mk = maskers(tR, mR, delta, kappa, T)
        if mk is not None:
            keep = core_mask(par, hid)
            if not keep.all():
                ni = np.cumsum(keep) - 1
                par = np.where(par >= 0, ni[np.maximum(par, 0)], -1)[keep]
                t, m, hid = t[keep], m[keep], hid[keep]
            nn = propose_invisible(t, m, bgrate, K, alpha, c, p, beta, T, mk[0], mk[1], mk[2], mk[3], delta, kappa,
                                   ot, om, op)
            if nn:
                n0 = t.size
                pp = op[:nn]
                pp = np.where(pp <= -2, n0 + (-2 - pp), pp)
                ta = np.concatenate([t, ot[:nn]])
                ma = np.concatenate([m, om[:nn]])
                ha = np.concatenate([hid, np.ones(nn, bool)])
                pa = np.concatenate([par, pp])
                o = np.argsort(ta, kind="stable")
                inv = np.empty_like(o)
                inv[o] = np.arange(o.size)
                pa = np.where(pa >= 0, inv[np.maximum(pa, 0)], -1)
                t, m, hid, par = ta[o], ma[o], ha[o], pa[o]
        n = t.size
        nchild = np.bincount(par[par >= 0], minlength=n).astype(float)
        beta = gr_beta(m)
        rem = np.minimum(T - t, HORIZON)
        S = nchild.sum()
        sm = float(nchild @ m)
        z = 1.0 - (1.0 + HORIZON / c) ** (1.0 - p)
        Gl = (1.0 - (1.0 + rem / c) ** (1.0 - p)) / z

        def f_a(a):
            e = np.exp(a * m) @ Gl
            return -(S * math.log(S / e) + a * sm - S)
        alpha = minimize_scalar(f_a, bounds=(0.2, 3.5), method="bounded", options=dict(xatol=1e-6)).x
        K = S / (np.exp(alpha * m) @ Gl)
        ch = par >= 0
        dly = t[ch] - t[par[ch]]
        pe = K * np.exp(alpha * m)

        def f_cp(x):
            cc, pp_ = math.exp(x[0]), 1.0 + math.exp(x[1])
            zz = 1.0 - (1.0 + HORIZON / cc) ** (1.0 - pp_)
            ll = dly.size * math.log((pp_ - 1.0) / (cc * zz)) - pp_ * np.sum(np.log1p(dly / cc))
            return -(ll - pe @ ((1.0 - (1.0 + rem / cc) ** (1.0 - pp_)) / zz))
        r = minimize(f_cp, [math.log(c), math.log(p - 1.0)], method="L-BFGS-B",
                     bounds=[(math.log(1e-5), 0.0), (math.log(0.01), math.log(2.0))])
        c, p = math.exp(r.x[0]), 1.0 + math.exp(r.x[1])
        y = np.bincount(np.minimum((t[par < 0] / CELL).astype(np.int64), ncell - 1), minlength=ncell).astype(float)
        bgrate, rates, P, pi0 = hmm_level(y, clen, rates, P, pi0)
        if mk is not None:
            rec.append((alpha, beta / math.log(10.0), p, float(np.mean(par >= 0)), float(hid.sum()),
                        float(np.mean(((par)[~hid] >= 0) & hid[np.maximum((par)[~hid], 0)]))))
    a = np.array(rec)
    return a[a.shape[0] // 2:].mean(axis=0)


def _w(x):
    return chain(*x)


def _own_module():
    """This file imported under its own name, so spawned workers find the worker function even when the file
    runs through runpy (an entry point) rather than as the main script."""
    import importlib
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    return importlib.import_module(os.path.splitext(os.path.basename(__file__))[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    t0 = time.time()
    cat = np.genfromtxt(os.path.join(a.data_dir, "catalog.csv"), delimiter=",", names=True)
    rr = np.genfromtxt(os.path.join(a.data_dir, "record.csv"), delimiter=",", names=True)
    s0, s1 = float(rr["start"]), float(rr["end"])
    tR = np.ascontiguousarray(cat["time"] - s0, float)
    mR = np.ascontiguousarray(cat["magnitude"] - MBASE, float)
    o = np.argsort(tR, kind="stable")
    tR, mR = tR[o], mR[o]
    jobs = [(tR, mR, s1 - s0, 777 + 31 * k, t0 + GUARD) for k in range(2)]
    import multiprocessing as mp
    own = _own_module()            # before the pool: spawned workers inherit sys.path at creation
    with mp.get_context("spawn").Pool(2) as pool:
        res = pool.map(own._w, jobs)
    e = np.mean(res, axis=0)
    out = dict(alpha=float(e[0]), b_value=float(e[1]), triggered_fraction=float(min(max(e[3], 0.0), 1.0)), missed_events=float(max(e[4], 0.0)),
               hidden_parent_fraction=float(min(max(e[5], 0.0), 1.0)))
    with open(a.output, "w") as f:
        json.dump(out, f)
    print(json.dumps(dict(out, seconds=round(time.time() - t0, 1))), file=sys.stderr)


if __name__ == "__main__":
    main()
