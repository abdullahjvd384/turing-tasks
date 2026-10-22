"""Reference estimator: bout lengths of two alternating behavioural states from hourly collar records.

Model (as stated in the instruction): the behaviour alternates between two states; encamped bouts last
2..120 hours and travelling bouts 2..40 hours, i.i.d. from a state-specific distribution p_s of unknown form; tracking starts at a time
unrelated to the behaviour (stationary start) and stops at a time unrelated to it; a record is lost with a
state-dependent probability; a recorded hour gives the step length (animal-specific scale factor times a
draw from the state's step law) and the turning angle, independent given the states.

Estimation: maximum likelihood by EM for the explicit-duration hidden semi-Markov model, everything
nonparametric:
  * p_s(d): free probabilities on d = 2..120 (encamped) and d = 2..40 (travelling);
  * step law of each state: density of log(step) - delta_a as a mixture of fixed Gaussian kernels on a grid
    (free weights); delta_a = log of animal a's scale factor (one free number per animal);
  * angle law of each state: 36-bin circular histogram; loss probability of each state: free.
Exact handling of the censored bouts at both ends of each track:
  * the first bout is the bout in progress at a stationary start: P(state s, first bout ends at hour r) =
    P(D_s >= r) / (mu_E + mu_T); its complete length is latent with P(D = d) proportional to p_s(d), d >= r;
  * the last bout is right-censored: P(D_s >= observed length);
  * a single bout covering the whole track has weight sum_{r > T} P(D_s >= r) / (mu_E + mu_T).
The complete-data log-likelihood of the bout lengths is sum_bouts log p(D) - n_tracks log(mu_E + mu_T); its
maximiser p_s(d) = n_s(d) / (kappa_s + n_tracks d / M) (M = mu_E + mu_T) is found by a fixed point.
The E-step is the exact forward-backward recursion over bout end points (log space), parallel over animals.

Output: mean bout length mu_s and time-weighted mean bout length E[D_s^2] / E[D_s] of each state, from the
fitted p_s. The encamped state is the one whose step lengths are shorter.
"""
import argparse
import json
import math

import numpy as np
import numba as nb
import pandas as pd

DMIN, DMAX = 2, 120
SUPPORT = (120, 40)   # largest bout length of internal state 0 (encamped, short steps) and 1 (travelling)
NK = 48            # kernels of the log-step density
NA = 36            # angle bins
NEG = -1e300


# ----------------------------------------------------------------------------- data
def load(data_dir):
    df = pd.read_csv(f"{data_dir}/records.csv")
    tracks = []
    for _, g in df.groupby("animal", sort=True):
        g = g.sort_values("hour")
        hours = g["hour"].to_numpy()
        if not np.array_equal(hours, np.arange(hours[0], hours[0] + len(hours))):
            raise ValueError("hours of an animal are not consecutive")
        step = g["step"].to_numpy(float)
        ang = g["angle"].to_numpy(float)
        miss = np.isnan(step) | np.isnan(ang)
        z = np.where(miss, 0.0, np.log(np.where(miss, 1.0, np.maximum(step, 1e-3))))
        a = np.where(miss, 0.0, ang)
        abin = np.floor((a + math.pi) / (2 * math.pi) * NA).astype(np.int64) % NA
        tracks.append((z, abin, miss.astype(np.int64)))
    T = np.array([len(t[0]) for t in tracks], np.int64)
    off = np.concatenate([[0], np.cumsum(T)]).astype(np.int64)
    Z = np.concatenate([t[0] for t in tracks])
    AB = np.concatenate([t[1] for t in tracks])
    MS = np.concatenate([t[2] for t in tracks])
    return Z, AB, MS, off


# ----------------------------------------------------------------------------- numerics
@nb.njit(cache=True)
def _lse2(a, b):
    if a < b:
        a, b = b, a
    if b <= NEG:
        return a
    return a + math.log1p(math.exp(b - a))


@nb.njit(cache=True)
def _track_estep(le, logp, logS, logTail, logM, start_eq, censor_last, cnt, occ, comp):
    """One track. le[t, s] = log emission of hour t (0-based). logp[s, d], logS[s, l] = log P(D_s >= l),
    logTail[s, T] = log sum_{r > T} P(D_s >= r). Adds expected bout-length counts (complete-data, with
    latent complete lengths of censored bouts allocated in comp[s, ...] by the caller) to cnt, state
    occupancies to occ. Returns log-likelihood.
    start_eq: 1 = stationary start (exact), 0 = the track starts at the start of a bout.
    censor_last: 1 = last bout right-censored (exact), 0 = last bout treated as complete."""
    T = le.shape[0]
    C = np.zeros((T + 1, 2))
    for t in range(T):
        for s in range(2):
            C[t + 1, s] = C[t, s] + le[t, s]
    F = np.full((T + 1, 2), NEG)
    B = np.full((T + 1, 2), NEG)
    buf = np.empty(DMAX + 1)
    # largest bout length with positive probability in each state (bounds every loop over bout lengths)
    top = np.zeros(2, np.int64)
    for s in range(2):
        k = DMAX
        while k > DMIN and logp[s, k] <= NEG:
            k -= 1
        top[s] = k
    # first-bout weight of a bout of state s ending at r (1-based), r < T
    for t in range(1, T):
        for s in range(2):
            o = 1 - s
            if start_eq == 1:
                acc = (logS[s, t] - logM + C[t, s]) if t <= DMAX else NEG
            else:
                acc = (logp[s, t] + math.log(0.5) + C[t, s]) if (t <= DMAX and t >= DMIN) else NEG
            dmax = min(top[s], t - 1)
            mx = acc
            for d in range(DMIN, dmax + 1):
                v = F[t - d, o] + logp[s, d] - C[t - d, s]
                buf[d] = v
                if v > mx - C[t, s]:
                    mx = v + C[t, s]
            if mx > NEG:
                tot = math.exp(acc - mx) if acc > NEG else 0.0
                for d in range(DMIN, dmax + 1):
                    tot += math.exp(buf[d] + C[t, s] - mx)
                F[t, s] = mx + math.log(tot)
            else:
                F[t, s] = NEG
    # backward
    for t in range(T - 1, 0, -1):
        for s in range(2):
            o = 1 - s
            ell = T - t
            if censor_last == 1:
                acc = (logS[o, ell] + C[T, o] - C[t, o]) if ell <= DMAX else NEG
            else:
                acc = (logp[o, ell] + C[T, o] - C[t, o]) if (ell <= DMAX and ell >= DMIN) else NEG
            dmax = min(top[o], T - t - 1)
            mx = acc
            for d in range(DMIN, dmax + 1):
                v = logp[o, d] + C[t + d, o] - C[t, o] + B[t + d, o]
                buf[d] = v
                if v > mx:
                    mx = v
            if mx > NEG:
                tot = math.exp(acc - mx) if acc > NEG else 0.0
                for d in range(DMIN, dmax + 1):
                    tot += math.exp(buf[d] - mx)
                B[t, s] = mx + math.log(tot)
            else:
                B[t, s] = NEG
    # likelihood
    logL = NEG
    for s in range(2):
        o = 1 - s
        if start_eq == 1:
            whole = logTail[s, T] - logM + C[T, s] if T < DMAX else NEG
        else:
            whole = NEG
            if T <= DMAX:
                whole = (logS[s, T] if censor_last == 1 else (logp[s, T] if T >= DMIN else NEG)) + math.log(0.5) + C[T, s]
        logL = _lse2(logL, whole)
        for ell in range(1, min(top[s], T - 1) + 1):
            lastw = logS[s, ell] if censor_last == 1 else (logp[s, ell] if ell >= DMIN else NEG)
            logL = _lse2(logL, F[T - ell, o] + lastw + C[T, s] - C[T - ell, s])
    # posteriors
    diff = np.zeros((T + 2, 2))
    for s in range(2):
        o = 1 - s
        # whole-track bout
        if start_eq == 1:
            whole = logTail[s, T] - logM + C[T, s] if T < DMAX else NEG
        else:
            whole = NEG
            if T <= DMAX:
                whole = (logS[s, T] if censor_last == 1 else (logp[s, T] if T >= DMIN else NEG)) + math.log(0.5) + C[T, s]
        w = math.exp(whole - logL) if whole > NEG else 0.0
        if w > 0.0:
            diff[1, s] += w
            diff[T + 1, s] -= w
            if start_eq == 1:
                comp[s, 0, T] += w            # kind 0: covers the whole track of length T
            elif censor_last == 1:
                comp[s, 2, T] += w            # right-censored at T
            else:
                cnt[s, T] += w
        for t in range(1, T):
            # first bout ending at t
            if start_eq == 1:
                first = (logS[s, t] - logM + C[t, s]) if t <= DMAX else NEG
            else:
                first = (logp[s, t] + math.log(0.5) + C[t, s]) if (t <= DMAX and t >= DMIN) else NEG
            if first > NEG:
                w = math.exp(first + B[t, s] - logL)
                diff[1, s] += w
                diff[t + 1, s] -= w
                if start_eq == 1:
                    comp[s, 1, t] += w        # kind 1: first bout, observed part t
                else:
                    cnt[s, t] += w
            dmax = min(top[s], t - 1)
            for d in range(DMIN, dmax + 1):
                v = F[t - d, o] + logp[s, d] + C[t, s] - C[t - d, s] + B[t, s] - logL
                if v > -700.0:
                    w = math.exp(v)
                    cnt[s, d] += w
                    diff[t - d + 1, s] += w
                    diff[t + 1, s] -= w
        # last bout of observed length ell
        for ell in range(1, min(top[s], T - 1) + 1):
            lastw = logS[s, ell] if censor_last == 1 else (logp[s, ell] if ell >= DMIN else NEG)
            v = F[T - ell, o] + lastw + C[T, s] - C[T - ell, s] - logL
            if v > -700.0:
                w = math.exp(v)
                diff[T - ell + 1, s] += w
                diff[T + 1, s] -= w
                if censor_last == 1:
                    comp[s, 2, ell] += w      # kind 2: last bout, observed part ell
                else:
                    cnt[s, ell] += w
    for s in range(2):
        acc = 0.0
        for t in range(1, T + 1):
            acc += diff[t, s]
            occ[t - 1, s] = acc
    return logL


@nb.njit(parallel=True, cache=True)
def estep(LE, off, logp, logS, logTail, logM, start_eq, censor_last):
    n = off.shape[0] - 1
    TT = off[n]
    cnt_a = np.zeros((n, 2, DMAX + 1))
    comp_a = np.zeros((n, 2, 3, DMAX + 1 + 1000))
    occ = np.zeros((TT, 2))
    ll = np.zeros(n)
    for a in nb.prange(n):
        le = LE[off[a]:off[a + 1]]
        ll[a] = _track_estep(le, logp, logS, logTail, logM, start_eq, censor_last,
                             cnt_a[a], occ[off[a]:off[a + 1]], comp_a[a])
    return ll.sum(), cnt_a.sum(axis=0), comp_a.sum(axis=0), occ


@nb.njit(parallel=True, cache=True)
def estep_animals(LE, off, logp, logS, logTail, logM, start_eq=1, censor_last=1):
    """Exact E-step per animal (stationary start, censored last bout): log-likelihood, expected bout-length
    counts and censored-bout records of each animal, and the state occupancy of every hour."""
    n = off.shape[0] - 1
    TT = off[n]
    cnt_a = np.zeros((n, 2, DMAX + 1))
    comp_a = np.zeros((n, 2, 3, DMAX + 1))
    occ = np.zeros((TT, 2))
    ll = np.zeros(n)
    for a in nb.prange(n):
        le = LE[off[a]:off[a + 1]]
        ll[a] = _track_estep(le, logp, logS, logTail, logM, start_eq, censor_last, cnt_a[a], occ[off[a]:off[a + 1]],
                             comp_a[a])
    return ll, cnt_a, comp_a, occ


def dwell_tables(p):
    """log p, log P(D >= l) for l = 0..DMAX+1, and log sum_{r > T} P(D >= r) for T = 0..DMAX+1000."""
    with np.errstate(divide="ignore"):
        logp = np.where(p > 0, np.log(np.maximum(p, 1e-300)), NEG)
    S = np.zeros((2, DMAX + 2))
    for s in range(2):
        S[s, :DMAX + 1] = np.cumsum(p[s, ::-1])[::-1]          # S[l] = sum_{d >= l} p(d)
    S[:, DMAX + 1] = 0.0
    tail = np.zeros((2, DMAX + 1 + 1000))
    for s in range(2):
        cs = np.cumsum(S[s, ::-1])[::-1]                         # cs[l] = sum_{r >= l} S[r]
        for T in range(min(DMAX + 1, tail.shape[1])):
            tail[s, T] = cs[T + 1] if T + 1 <= DMAX + 1 else 0.0
    with np.errstate(divide="ignore"):
        logS = np.where(S > 0, np.log(np.maximum(S, 1e-300)), NEG)
        logTail = np.where(tail > 0, np.log(np.maximum(tail, 1e-300)), NEG)
    return logp, logS, logTail


def complete_counts(cnt, comp, p):
    """Allocate censored bouts to complete lengths in proportion to p (the E-step of the latent lengths)."""
    n = cnt.copy()
    d = np.arange(DMAX + 1)
    for s in range(2):
        ps = p[s]
        S = np.cumsum(ps[::-1])[::-1]
        for kind in (1, 2):                      # first bout ending at r / last bout of length l: D >= r
            for r in np.flatnonzero(comp[s, kind, :DMAX + 1] > 0):
                if S[r] > 0:
                    n[s, r:] += comp[s, kind, r] * ps[r:] / S[r]
        for T in np.flatnonzero(comp[s, 0] > 0):  # whole track of length T: D > T with weight p(D)(D - T)
            if 0 < T < DMAX:
                wts = ps * np.maximum(d - T, 0)
                if wts.sum() > 0:
                    n[s] += comp[s, 0, T] * wts / wts.sum()
    return n


def mstep_dwell(n, n_tracks, start_eq, p_old):
    """Maximise sum n_s(d) log p_s(d) - n_tracks log(mu_0 + mu_1) (stationary start) over the two pmfs."""
    d = np.arange(DMAX + 1, dtype=float)
    mask = d >= DMIN
    n = np.where(mask, np.maximum(n, 0.0), 0.0)
    if start_eq == 0:
        return n / n.sum(axis=1, keepdims=True)
    M = float(np.sum(d * p_old))
    p = p_old.copy()
    for _ in range(200):
        for s in range(2):
            c = n_tracks * d / M
            lo, hi = -c[mask].min() + 1e-12, n[s].sum() + 1.0
            # find kappa with sum n / (kappa + c) = 1
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                tot = np.sum(np.where(mask, n[s] / np.maximum(mid + c, 1e-300), 0.0))
                if tot > 1.0:
                    lo = mid
                else:
                    hi = mid
            kap = 0.5 * (lo + hi)
            p[s] = np.where(mask, n[s] / np.maximum(kap + c, 1e-300), 0.0)
            p[s] /= p[s].sum()
        M_new = float(np.sum(d * p))
        if abs(M_new - M) < 1e-10 * M:
            break
        M = M_new
    return p


# ----------------------------------------------------------------------------- emissions
class Emis:
    def __init__(self, Z, AB, MS, off):
        self.Z, self.AB, self.MS, self.off = Z, AB, MS, off
        obs = MS == 0
        lo, hi = np.quantile(Z[obs], [0.0005, 0.9995])
        self.grid = np.linspace(lo - 1.0, hi + 1.0, NK)
        self.h = self.grid[1] - self.grid[0]
        self.animal = np.repeat(np.arange(len(off) - 1), np.diff(off))
        self.delta = np.zeros(len(off) - 1)

    def init(self):
        Z, MS = self.Z, self.MS
        obs = MS == 0
        thr = np.quantile(Z[obs], 0.5)
        lowmed, highmed = np.median(Z[obs & (Z < thr)]), np.median(Z[obs & (Z >= thr)])
        self.w = np.vstack([np.exp(-0.5 * ((self.grid - m) / 0.8) ** 2) for m in (lowmed, highmed)])
        self.w /= self.w.sum(axis=1, keepdims=True)
        self.v = np.full((2, NA), 1.0 / NA)
        self.m = np.full(2, MS.mean())

    def kern(self, zc):
        return np.exp(-0.5 * ((zc[:, None] - self.grid[None, :]) / self.h) ** 2) / (self.h * math.sqrt(2 * math.pi))

    def logem(self):
        Z, AB, MS = self.Z, self.AB, self.MS
        zc = Z - self.delta[self.animal]
        K = self.kern(zc)
        le = np.empty((len(Z), 2))
        binw = 2 * math.pi / NA
        for s in range(2):
            f = K @ self.w[s]
            le[:, s] = np.where(MS == 1, math.log(self.m[s]),
                                math.log1p(-self.m[s]) + np.log(np.maximum(f, 1e-300))
                                + np.log(self.v[s, AB] / binw))
        return le

    def mstep(self, occ, fit_scale=True):
        Z, AB, MS = self.Z, self.AB, self.MS
        obs = MS == 1
        for s in range(2):
            g = occ[:, s]
            self.m[s] = min(max(np.sum(g * (MS == 1)) / max(g.sum(), 1e-12), 1e-6), 1 - 1e-6)
            go = g * (MS == 0)
            self.v[s] = np.bincount(AB, weights=go, minlength=NA) + 0.5
            self.v[s] /= self.v[s].sum()
        o = MS == 0
        zc = Z - self.delta[self.animal]
        K = self.kern(zc[o])
        for s in range(2):
            num = K * self.w[s][None, :]
            r = num / np.maximum(num.sum(axis=1, keepdims=True), 1e-300)
            self.w[s] = (occ[o, s][:, None] * r).sum(axis=0) + 1e-6
            self.w[s] /= self.w[s].sum()
        if fit_scale:
            self._fit_delta(occ)

    def _fit_delta(self, occ):
        o = self.MS == 0
        grid_d = np.linspace(-1.0, 1.0, 201)
        for a in range(len(self.off) - 1):
            sl = slice(self.off[a], self.off[a + 1])
            z = self.Z[sl][o[sl]]
            g = occ[sl][o[sl]]
            if len(z) == 0:
                continue

            def obj(dl):
                K = self.kern(z - dl)
                return -np.sum(g[:, 0] * np.log(np.maximum(K @ self.w[0], 1e-300))
                               + g[:, 1] * np.log(np.maximum(K @ self.w[1], 1e-300)))
            # golden-section search around the current value
            a_, b_ = self.delta[a] - 0.3, self.delta[a] + 0.3
            gr = (math.sqrt(5) - 1) / 2
            c_, d_ = b_ - gr * (b_ - a_), a_ + gr * (b_ - a_)
            fc, fd = obj(c_), obj(d_)
            for _ in range(25):
                if fc < fd:
                    b_, d_, fd = d_, c_, fc
                    c_ = b_ - gr * (b_ - a_)
                    fc = obj(c_)
                else:
                    a_, c_, fc = c_, d_, fd
                    d_ = a_ + gr * (b_ - a_)
                    fd = obj(d_)
            self.delta[a] = 0.5 * (a_ + b_)
        self.delta -= self.delta.mean()


def init_dwell(mean_guess=(12.0, 6.0)):
    p = np.zeros((2, DMAX + 1))
    d = np.arange(DMAX + 1)
    for s in range(2):
        q = 1.0 / (mean_guess[s] - DMIN + 1.0)
        p[s, DMIN:SUPPORT[s] + 1] = q * (1 - q) ** (d[DMIN:SUPPORT[s] + 1] - DMIN)
        p[s] /= p[s].sum()
    return p


def fit_pooled(Z, AB, MS, off, start_eq=1, censor_last=1, fit_scale=True, max_iter=400, tol=1e-7, verbose=False,
        dwell_mstep=None, emis=None, p_init=None):
    em = emis if emis is not None else Emis(Z, AB, MS, off)
    if emis is None:
        em.init()
    p = init_dwell() if p_init is None else p_init.copy()
    n_tracks = len(off) - 1
    old = -np.inf
    hist = []
    for it in range(max_iter):
        logp, logS, logTail = dwell_tables(p)
        d = np.arange(DMAX + 1)
        M = float(np.sum(d * p))
        LE = em.logem()
        ll, cnt, comp, occ = estep(LE, off, logp, logS, logTail, math.log(M), start_eq, censor_last)
        n = complete_counts(cnt, comp, p)
        if dwell_mstep is None:
            p = mstep_dwell(n, n_tracks, start_eq, p)
        else:
            p = dwell_mstep(n, n_tracks, p)
        em.mstep(occ, fit_scale=fit_scale)
        q = _moments(p)
        hist.append(q)
        if verbose and it % 20 == 0:
            print(it, ll, np.round(q, 3), flush=True)
        # stop when the log-likelihood has settled and none of the four moments has moved by more than
        # 1e-4 (relative) over the last 10 iterations
        if it >= 20 and abs(ll - old) < tol * abs(ll) * 10 and np.max(np.abs(hist[-1] / hist[-11] - 1)) < 1e-4:
            break
        old = ll
    return p, em, ll


def _moments(p):
    d = np.arange(DMAX + 1)
    mu = (p * d).sum(axis=1)
    return np.concatenate([mu, (p * d * d).sum(axis=1) / mu])


# ----------------------------------------------------------------------------- heterogeneous animals
THETA = np.exp(np.linspace(math.log(0.5), math.log(2.0), 9))    # grid for the tempo factors
BASE = ((3.0, 60.0), (3.0, 20.0))                              # stated supports of the base laws X_s
BW = 0.25                                                      # base-law histogram bin width


def base_maps():
    """A[s][k, d, b]: share of base bin b that theta_k maps to bout length d = round(theta_k x) (halves up),
    so p_s(d | theta_k) = sum_b A[s][k, d, b] h_s[b] for a base histogram h_s (uniform within each bin);
    c[s][k, b] = sum_d d A[s][k, d, b]."""
    A, c = [], []
    for s in range(2):
        edges = np.arange(BASE[s][0], BASE[s][1] + 1e-9, BW)
        nb_ = len(edges) - 1
        As = np.zeros((len(THETA), DMAX + 1, nb_))
        for k, th in enumerate(THETA):
            lo, hi = th * edges[:-1], th * edges[1:]
            for d in range(DMIN, DMAX + 1):
                ov = np.minimum(hi, d + 0.5) - np.maximum(lo, d - 0.5)
                As[k, d] = np.maximum(ov, 0.0) / (hi - lo)
        A.append(As)
        c.append(np.einsum("kdb,d->kb", As, np.arange(DMAX + 1, dtype=float)))
    return A, c


def _pk(A, h, k):
    return np.vstack([A[0][k] @ h[0], A[1][k] @ h[1]])


def _h_from_pooled(p):
    """Base histograms whose theta = 1 image is the pooled pmf (bins inside [d - 0.5, d + 0.5) share p(d))."""
    h = []
    for s in range(2):
        edges = np.arange(BASE[s][0], BASE[s][1] + 1e-9, BW)
        mid = 0.5 * (edges[:-1] + edges[1:])
        d = np.clip(np.floor(mid + 0.5).astype(int), DMIN, DMAX)
        hs = p[s][d] + 1e-6
        h.append(hs / hs.sum())
    return h


def mstep_base(m, Ak, c, h_old):
    """Maximise sum_s sum_b m_s[b] log h_s[b] - sum_k Ak[k] log M_k, M_k = sum_s c_s[k] . h_s (the stationary
    start of an animal of tempo theta_k), over the two base histograms: h_s[b] = m_s[b] / (kappa_s +
    sum_k Ak[k] c_s[k, b] / M_k), with kappa_s by bisection and M_k by fixed point."""
    h = [x.copy() for x in h_old]
    for _ in range(200):
        M = c[0] @ h[0] + c[1] @ h[1]
        for s in range(2):
            g = (Ak / M) @ c[s]
            mask = m[s] > 0
            gmin = g[mask].min()
            lo, hi = -gmin + max(1e-12, 1e-12 * abs(gmin)), m[s].sum() + 1.0
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                if np.sum(m[s][mask] / (mid + g[mask])) > 1.0:
                    lo = mid
                else:
                    hi = mid
            hs = np.where(mask, m[s] / np.maximum(0.5 * (lo + hi) + g, 1e-300), 0.0)
            h[s] = hs / hs.sum()
        M_new = c[0] @ h[0] + c[1] @ h[1]
        if np.max(np.abs(M_new / M - 1)) < 1e-11:
            break
    return h


def frailty_estep(em, h, w, A, off, start_eq=1, censor_last=1):
    """One E-step of the heterogeneous-animal model: the exact per-animal E-step under every tempo theta_k, the
    animals' tempo posteriors r[a, k] ~ w_k L_a(theta_k), and the expected complete-data statistics: Ak[k] = sum_a
    r[a, k], the base-bin masses m[s][b] (bout-length counts of every tempo allocated to the bins that round to
    them) and the hourly state occupancies. Returns (log-likelihood, Ak, m, occ)."""
    K, n = len(THETA), len(off) - 1
    animal_of_hour = np.repeat(np.arange(n), np.diff(off))
    d = np.arange(DMAX + 1, dtype=float)
    LE = em.logem()
    lmat = np.empty((n, K))
    res = []
    for k in range(K):
        pk = _pk(A, h, k)
        logp, logS, logTail = dwell_tables(pk)
        M = float((d * pk).sum())
        ll_a, cnt_a, comp_a, occ_k = estep_animals(LE, off, logp, logS, logTail, math.log(M), start_eq, censor_last)
        lmat[:, k] = ll_a
        res.append((pk, cnt_a, comp_a, occ_k))
    lp = lmat + np.log(np.maximum(w, 1e-300))
    mx = lp.max(axis=1, keepdims=True)
    r = np.exp(lp - mx)
    tot = r.sum(axis=1, keepdims=True)
    ll = float((mx[:, 0] + np.log(tot[:, 0])).sum())
    r /= tot
    occ = np.zeros((off[-1], 2))
    m = [np.zeros_like(h[0]), np.zeros_like(h[1])]
    for k, (pk, cnt_a, comp_a, occ_k) in enumerate(res):
        occ += r[animal_of_hour, k][:, None] * occ_k
        nk = complete_counts(np.einsum("a,asd->sd", r[:, k], cnt_a), np.einsum("a,asjd->sjd", r[:, k], comp_a), pk)
        for s in range(2):
            ratio = np.where(pk[s] > 0, nk[s] / np.maximum(pk[s], 1e-300), 0.0)
            m[s] += (ratio @ A[s][k]) * h[s]
    return ll, r.sum(axis=0), m, occ


def fit(Z, AB, MS, off, max_iter=400, verbose=False, start_eq=1, censor_last=1):
    """Heterogeneous-animal HSMM: animal a has tempo theta_a (free weights w on the grid THETA); given theta_a its
    bout lengths are round(theta_a X_s) with free base histograms h_s; emissions, loss and animal step scales as in
    the pooled model. EM: the pooled fit initialises emissions and base laws; each iteration runs the exact
    per-animal E-step under every theta_k, forms the posterior of each animal's tempo, and updates w, the base
    histograms (exact M-step incl. the stationary-start term) and the emissions."""
    p0, em, _ = fit_pooled(Z, AB, MS, off, start_eq=start_eq, censor_last=censor_last)
    A, c = base_maps()
    h = _h_from_pooled(p0)
    K, n = len(THETA), len(off) - 1
    w = np.full(K, 1.0 / K)
    old, hist = -np.inf, []
    for it in range(max_iter):
        ll, Ak, m, occ = frailty_estep(em, h, w, A, off, start_eq, censor_last)
        w = Ak / n
        h = mstep_base(m, Ak if start_eq == 1 else 0.0 * Ak, c, h)   # no stationary-start term otherwise
        em.mstep(occ)
        out = _summary_values(A, h, w)
        hist.append(out)
        if verbose and it % 10 == 0:
            print(it, round(ll, 3), np.round(out, 3), flush=True)
        # EM moves slowly along the tempo/base-law trade-off; stop when no output has moved by more than 0.1 %
        # over the last 10 iterations (the remaining drift is then a fraction of a percent)
        if it >= 20 and np.max(np.abs(hist[-1] / hist[-11] - 1)) < 1e-3:
            break
        old = ll
    return h, w, em, ll


def _summary_values(A, h, w):
    d = np.arange(DMAX + 1, dtype=float)
    muE = np.array([d @ (A[0][k] @ h[0]) for k in range(len(THETA))])
    muT = np.array([d @ (A[1][k] @ h[1]) for k in range(len(THETA))])
    mE, mT = w @ muE, w @ muT
    return np.array([mE, mT, math.sqrt(max(w @ muE ** 2 - mE ** 2, 0.0))])


def summarise(h, w, em):
    """mean_encamped / mean_travelling: average over the animals of each animal's mean bout length (at the EM fixed
    point the tempo weights are the animals' average posterior, so this equals the average of the posterior means);
    sd_encamped: the between-animal SD of the animals' mean encamped bout length under the fitted tempo law.
    Internal state 0 is the short-step (encamped) state; checked here."""
    med = [em.grid[np.searchsorted(np.cumsum(em.w[s]), 0.5)] for s in range(2)]
    if int(np.argmin(med)) != 0:
        raise RuntimeError("label switch: internal state 0 is not the short-step state")
    A, _ = base_maps()
    mE, mT, sdE = _summary_values(A, h, w)
    return {"mean_encamped": float(mE), "mean_travelling": float(mT), "sd_encamped": float(sdE)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    Z, AB, MS, off = load(args.data_dir)
    h, w, em, ll = fit(Z, AB, MS, off)
    res = summarise(h, w, em)
    with open(args.output, "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
