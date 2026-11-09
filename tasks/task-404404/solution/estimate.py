"""Reference estimator for listener-pool-dispersion.

Model (the stated one; the parts whose form is not stated are made flexible):
  * answers: each of the M_ij = n_i - [i == j] males of species i (census n) answers a species-j song with salience nu
    at most once, with probability nu q_ij, after 1.5 s plus a delay from the stated truncated power law g_j on [0, 120] s;
    so the species-i answers of a song are Binomial(M_ij, nu q_ij) and A_ij = M_ij q_ij E[nu];
  * salience: i.i.d. per song, unrestricted law on a 33-point grid on [0, 3.2] (the stated law has mean 1 and support in
    [0, 3]; q and the grid scale trade off, so the reported matrix is M q E[nu] and the variance Var(nu) / E[nu]^2);
  * spontaneous songs: a_i(t) phi_i(half hour of day), phi a 48-bin daily profile, a_i a Markov jump process on a 31-point
    log grid (60-s slots; keep the level with probability 1 - p, otherwise redraw from a log-normal prior), sampled by
    forward filtering and backward sampling.
Busy period: after each onset a male is busy for d = 2 s + Exp(mean 0.5 s); a song he means to start while busy is sung
when the busy period ends (at most one waits; further ones are not sung). So a song k may have waited behind an earlier
song l of its species 2-5 s before it (the singer's own previous song; d > 5 s has probability e^-6 = 0.25 % and is
ignored): its route is a latent variable sampled with its cause. Held behind l (density f(d) = 2 e^(-2 (d - 2)) / s at
d = t_k - t_l): the intended onset lies in (t_l, t_k), so the singer's spontaneous rate
(one male: the species rate / n_i) and his answer delay density become masses over that window, l cannot be its parent,
and an answer's delay enters the kernel fit interval-censored. Not held (free): only males that are not busy can sing it;
a male whose last onset was g s before is busy with probability 1 (g < 2) or e^(-2 (g - 2)), and the spontaneous
rate and listener pools scale by the expected share of free males (for a lone male exactly P(d < g)).

Fit: stochastic EM. Each song's cause (spontaneous, or an answer to a song 1.5 to 121.5 s earlier) is redrawn by a Gibbs
sweep in time order with the salience of the candidate parent integrated out: making song k (species i) an answer of
song l (species j) multiplies the likelihood by
    (M_ij - h_il) g_j(lag - 1.5) E[ nu q_ij / (1 - nu q_ij G_l) | answers of l other than k ],
h_il the number of species-i answers l already has (one listener fewer is free) and G_l the share of the delay law
inside the record. The posterior expectation uses l's answer counts of every species and is tabulated per sweep for
songs far from the end of the record. M-step every sweep: the salience law (25 EM iterations of the mixing law over the
songs' answer counts), q by the exact binomial score, the kernels (truncated likelihood), the profile and the level
parameters. Start: salience law with half its mass at 0 and the rest uniform on the grid (a dispersed start: from a
near-constant law the chain needs hundreds of sweeps to build the dispersion up). 400 sweeps, fixed seed, the second
half averaged; a wall-time guard stops the sweeps after 500 s and averages the second half of the completed ones.

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

NSP = 3
LATENCY = 1.5
SUPPORT = 120.0
DEAD = 2.0           # busy period after each onset: DEAD + Exp(mean BMEAN) s
BMEAN = 0.5
DMAX = 5.0           # hold window cut (P(d > DMAX) = e^-6)
NHOLD = 4            # at most two songs of each of two males lie 2-5 s back
REACH = LATENCY + SUPPORT + DMAX
DAY = 86400.0
NBIN = 48            # half-hour bins of the daily profile
STEP = 60.0          # level grid step (s)
NLEV = 31
LOGSPAN = 2.5
NG = 33
NUGRID = np.linspace(0.0, 3.2, NG)
PCAP = 0.995         # largest answer probability used in the logarithms
INNER = 25
SWEEPS = 400
BUDGET = float(os.environ.get("LPD_BUDGET", "500"))   # wall-time guard (s); development runs may raise it
C_BOUNDS = (1.0, 10.0)
G_BOUNDS = (0.7, 1.5)


# ------------------------------------------------------------------ delay law (latency + truncated Lomax)
@njit(cache=False)
def delay_pdf(s, c, g):
    x = s - LATENCY
    if x < 0.0 or x > SUPPORT:
        return 0.0
    return (g / c) * (1.0 + x / c) ** (-(1.0 + g)) / (1.0 - (1.0 + SUPPORT / c) ** (-g))


@njit(cache=False)
def delay_cdf(s, c, g):
    x = s - LATENCY
    if x <= 0.0:
        return 0.0
    if x >= SUPPORT:
        return 1.0
    return (1.0 - (1.0 + x / c) ** (-g)) / (1.0 - (1.0 + SUPPORT / c) ** (-g))


@njit(cache=False)
def neg_delay_ll(x, lags, lower, horizon, weight, full_mass):
    """Negative truncated log-likelihood of the answer delays of one singing species: sum log g(lag) (or, for an answer
    that waited for a busy period, log of the delay-law mass over [lower, lag]: its intended window) minus n log(sum of the
    weights of the songs times the share of the delay law inside the record); full_mass is the weight of the songs whose
    whole delay law lies inside the record, horizon / weight the others."""
    c = math.exp(x[0]); g = math.exp(x[1])
    v = 0.0
    for r in range(lags.shape[0]):
        s = lags[r]
        if lower[r] >= 0.0:
            v += math.log(max(delay_cdf(s, c, g) - delay_cdf(lower[r], c, g), 1e-300))
        else:
            v += math.log(max(delay_pdf(s, c, g), 1e-300))
    mass = full_mass
    for b in range(horizon.shape[0]):
        mass += weight[b] * delay_cdf(horizon[b], c, g)
    return -(v - lags.shape[0] * math.log(mass))


def inside_share(left, sp, cpar, gpar, tail):
    """G_l: share of song l's delay law inside the record (1 except for songs in the last 121.5 s)."""
    out = np.ones(left.shape[0])
    for k in tail:
        out[k] = delay_cdf(left[k], cpar[sp[k]], gpar[sp[k]])
    return out


@njit(cache=False)
def busy_marks(t, sp):
    """For every song: up to two earlier songs of its species 2-3 s before it (it may have waited behind one of them: hold
    candidates) and the expected number of males of its species busy at its onset (sum over the songs of the species in
    the 3 s before of P(their singer is still busy): 1 below 2 s, 3 - g between 2 and 3 s)."""
    n = t.shape[0]
    hc = np.full((n, NHOLD), -1, np.int64); bexp = np.zeros(n)
    lo = 0
    for k in range(n):
        while t[k] - t[lo] > DMAX + 0.0015:
            lo += 1
        m = 0
        for l in range(lo, k):
            if sp[l] != sp[k]:
                continue
            g = t[k] - t[l]
            if g < DEAD - 0.0015:
                bexp[k] += 1.0
            else:
                b = math.exp(-(g - DEAD) / BMEAN) if g > DEAD else 1.0
                bexp[k] += b
                if m < NHOLD:
                    hc[k, m] = l; m += 1
    return hc, bexp


# ------------------------------------------------------------------ candidate parents
@njit(cache=False)
def candidates(t):
    n = t.shape[0]
    start = np.zeros(n + 1, np.int64)
    lo = 0
    for k in range(n):
        while t[k] - t[lo] > REACH:
            lo += 1
        cnt = 0
        for l in range(lo, k):
            if t[k] - t[l] > LATENCY:
                cnt += 1
        start[k + 1] = start[k] + cnt
    src = np.empty(start[n], np.int64); gap = np.empty(start[n])
    lo = 0; pos = 0
    for k in range(n):
        while t[k] - t[lo] > REACH:
            lo += 1
        for l in range(lo, k):
            if t[k] - t[l] > LATENCY:
                src[pos] = l; gap[pos] = t[k] - t[l]; pos += 1
    return start, src, gap


# ------------------------------------------------------------------ activity level (FFBS)
@njit(cache=False)
def sample_levels(sp, slot, spont, profile, slot_bin, nslot, lev, prior, pswitch, u1, u2, path):
    nl = lev.shape[0]
    loglev = np.log(lev)
    counts = np.zeros((NSP, nslot))
    for k in range(sp.shape[0]):
        if spont[k]:
            counts[sp[k], slot[k]] += 1.0
    switches = 0.0; sumsq = 0.0; draws = 0.0
    fwd = np.empty((nslot, nl))
    for i in range(NSP):
        for s in range(nslot):
            expo = profile[i, slot_bin[s]] * STEP
            top = -1e300
            for q in range(nl):
                fwd[s, q] = counts[i, s] * loglev[q] - lev[q] * expo
                if fwd[s, q] > top:
                    top = fwd[s, q]
            norm = 0.0
            for q in range(nl):
                pred = prior[q] if s == 0 else (1.0 - pswitch) * fwd[s - 1, q] + pswitch * prior[q]
                fwd[s, q] = math.exp(fwd[s, q] - top) * pred
                norm += fwd[s, q]
            for q in range(nl):
                fwd[s, q] /= norm
        acc = 0.0; cur = nl - 1
        for q in range(nl):
            acc += fwd[nslot - 1, q]
            if u2[i, nslot - 1] <= acc:
                cur = q; break
        path[i, nslot - 1] = cur
        for s in range(nslot - 2, -1, -1):
            keep = (1.0 - pswitch) * fwd[s, cur]; jump = pswitch * prior[cur]
            if u1[i, s] < jump / (jump + keep):
                switches += 1.0; sumsq += loglev[cur] ** 2; draws += 1.0
                acc = 0.0; nxt = nl - 1
                for q in range(nl):
                    acc += fwd[s, q]
                    if u2[i, s] <= acc:
                        nxt = q; break
                cur = nxt
            path[i, s] = cur
        sumsq += loglev[path[i, 0]] ** 2; draws += 1.0
    return switches, sumsq, draws


# ------------------------------------------------------------------ salience posterior pieces
@njit(cache=False)
def answer_loglik(q, M, h, frac, j, grid, out):
    """out[g] = log P(answer counts h of a species-j song | nu = grid[g]); returns the maximum."""
    top = -1e300
    for g in range(grid.shape[0]):
        v = 0.0
        nu = grid[g]
        for i in range(NSP):
            if M[i, j] == 0:
                continue
            p = nu * q[i, j]
            if h[i] > 0:
                if p <= 0.0:
                    v = -1e300
                    break
                v += h[i] * math.log(p)
            if M[i, j] > h[i]:
                v += (M[i, j] - h[i]) * math.log(1.0 - min(p * frac, PCAP))
        out[g] = v
        if v > top:
            top = v
    return top


@njit(cache=False)
def answer_ratio(q, M, h, frac, j, i, logw, grid, buf):
    """E[nu q_ij / (1 - nu q_ij frac)] under the salience posterior of a species-j song with answer counts h."""
    answer_loglik(q, M, h, frac, j, grid, buf)
    top = -1e300
    for g in range(grid.shape[0]):
        buf[g] += logw[g]
        if buf[g] > top:
            top = buf[g]
    s0 = 0.0; s1 = 0.0
    for g in range(grid.shape[0]):
        if buf[g] < -1e299:
            continue
        e = math.exp(buf[g] - top)
        p = grid[g] * q[i, j]
        s0 += e; s1 += e * p / (1.0 - min(p * frac, PCAP))
    return s1 / s0


@njit(cache=False)
def ratio_table(q, M, logw, grid):
    """tab[j, h0, h1, h2, i]: answer_ratio for a song of species j far from the end of the record with answer counts h
    (counts up to min(M, 7) per species; larger counts are computed directly in the sweep)."""
    d0 = min(M[0].max(), 7) + 1; d1 = min(M[1].max(), 7) + 1; d2 = min(M[2].max(), 7) + 1
    tab = np.zeros((NSP, d0, d1, d2, NSP)); h = np.zeros(NSP, np.int64); buf = np.empty(grid.shape[0])
    for j in range(NSP):
        for a in range(min(M[0, j], d0 - 1) + 1):
            for b in range(min(M[1, j], d1 - 1) + 1):
                for c in range(min(M[2, j], d2 - 1) + 1):
                    h[0] = a; h[1] = b; h[2] = c
                    for i in range(NSP):
                        if M[i, j] > h[i]:
                            tab[j, a, b, c, i] = answer_ratio(q, M, h, 1.0, j, i, logw, grid, buf)
    return tab


@njit(cache=False)
def loglik_rows(sp, ans, frac, q, M, grid):
    n = sp.shape[0]
    out = np.empty((n, grid.shape[0])); h = np.zeros(NSP, np.int64); buf = np.empty(grid.shape[0])
    for l in range(n):
        for i in range(NSP):
            h[i] = ans[l, i]
        answer_loglik(q, M, h, frac[l], sp[l], grid, buf)
        for g in range(grid.shape[0]):
            out[l, g] = buf[g]
    return out


# ------------------------------------------------------------------ Gibbs sweep over the causes
@njit(cache=False)
def gibbs_sweep(sp, t, slot, hbin, start, src, gap, lev, path, profile, q, M, cpar, gpar, cause, parent, route, ans,
                frac, logw, grid, tab, u, panswer, hc, bexp, nind):
    """Redraw every song's (route, cause) in time order. Routes: free (r = -1) or held behind the hold candidate l."""
    n = sp.shape[0]
    wt = np.empty(16384); who = np.empty(16384, np.int64); via = np.empty(16384, np.int64)
    h = np.zeros(NSP, np.int64); buf = np.empty(grid.shape[0])
    for k in range(n):
        i = sp[k]
        if cause[k] == 1:
            ans[parent[k], i] -= 1
        rate = lev[path[i, slot[k]]] * profile[i, hbin[k]]
        ni = nind[i]
        freeshare = max(ni - bexp[k], 0.0) / ni                  # expected share of males of species i not busy
        m = 0; total = 0.0; spont = 0.0
        for rt in range(NHOLD + 1):                              # 0: free; rt > 0: held behind hc[k, rt - 1]
            if rt == 0:
                hold = -1; window = 0.0; fd = 1.0
                w0 = rate * freeshare
            else:
                hold = hc[k, rt - 1]
                if hold < 0:
                    break
                window = t[k] - t[hold]                          # intended onset in (t_hold, t_k)
                fd = math.exp(-max(window - DEAD, 0.0) / BMEAN) / BMEAN    # density of the busy period d = window
                w0 = rate * window / ni * fd                     # one male's spontaneous mass
            if w0 > 0.0:
                wt[m] = w0; who[m] = -1; via[m] = hold; total += w0; spont += w0; m += 1
            for r in range(start[k], start[k + 1]):
                if m >= 16380:
                    break
                l = src[r]; j = sp[l]
                if l == hold:
                    continue                                     # the singer's own previous song
                free = M[i, j] - ans[l, i]
                if free <= 0 or q[i, j] <= 0.0:
                    continue
                if rt == 0:
                    dens = delay_pdf(gap[r], cpar[j], gpar[j])
                else:
                    dens = delay_cdf(gap[r], cpar[j], gpar[j]) - delay_cdf(gap[r] - window, cpar[j], gpar[j])
                if dens <= 0.0:
                    continue
                if frac[l] >= 1.0 and ans[l, 0] < tab.shape[1] and ans[l, 1] < tab.shape[2] and ans[l, 2] < tab.shape[3]:
                    e = tab[j, ans[l, 0], ans[l, 1], ans[l, 2], i]
                else:
                    for ii in range(NSP):
                        h[ii] = ans[l, ii]
                    e = answer_ratio(q, M, h, frac[l], j, i, logw, grid, buf)
                if rt == 0:
                    pool = freeshare
                    if j == i and gap[r] < DMAX:                 # l's singer cannot answer l: only the other songs' busy
                        bl = 1.0 if gap[r] < DEAD else math.exp(-(gap[r] - DEAD) / BMEAN)
                        pool = bl * max(ni - 1 - (bexp[k] - bl), 0.0) / max(ni - 1, 1) + (1.0 - bl) * freeshare
                    v = free * dens * e * pool
                else:
                    v = free * dens * e / ni * fd                # one male, a listener of l with prob. M_ij / n_i
                if v > 0.0:
                    wt[m] = v; who[m] = l; via[m] = hold; total += v; m += 1
        if m == 0:                                               # cannot happen with valid data; keep it spontaneous
            cause[k] = 0; parent[k] = -1; route[k] = -1; panswer[k] = 0.0
            continue
        panswer[k] = 1.0 - spont / total
        x = u[k] * total; acc = 0.0; pick = m - 1
        for r in range(m):
            acc += wt[r]
            if x <= acc:
                pick = r; break
        route[k] = via[pick]
        if who[pick] < 0:
            cause[k] = 0; parent[k] = -1
        else:
            cause[k] = 1; parent[k] = who[pick]
            ans[who[pick], i] += 1


# ------------------------------------------------------------------ M-step helpers
def binomial_q(h, Mij, W, frac, qmax):
    """Root of the score sum_l [h_l / q - E(M - h_l) nu frac_l / (1 - nu q frac_l)] (bisection)."""
    if Mij == 0:
        return 0.0
    rest = (Mij - h).astype(float)
    total = float(h.sum())
    if total == 0.0:
        return 1e-7
    full = frac >= 1.0
    agg = (W[full] * rest[full, None]).sum(0)
    Wc, rc, fc = W[~full], rest[~full], frac[~full]

    def score(qv):
        v = total / qv - (agg * NUGRID / (1.0 - np.minimum(NUGRID * qv, PCAP))).sum()
        if len(fc):
            p = np.minimum(NUGRID[None, :] * qv * fc[:, None], PCAP)
            v -= (Wc * rc[:, None] * NUGRID[None, :] * fc[:, None] / (1.0 - p)).sum()
        return v

    lo, hi = 1e-7, qmax
    if score(hi) > 0:
        return hi
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if score(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fit(data_dir, sweeps=SWEEPS, seed=0, budget=BUDGET, start="dispersed"):
    t_start = time.time()
    rng = np.random.default_rng(seed)
    songs = pd.read_csv(os.path.join(data_dir, "calls.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    census = pd.read_csv(os.path.join(data_dir, "census.csv")).sort_values("species")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = songs["time"].to_numpy(float) - t0
    sp = songs["species"].to_numpy(np.int64)
    order = np.argsort(t, kind="stable"); t, sp = t[order], sp[order]
    n = len(t); T = t1 - t0
    nind = census["individuals"].to_numpy(np.int64)
    M = np.array([[nind[i] - (1 if i == j else 0) for j in range(NSP)] for i in range(NSP)], np.int64)
    nslot = int(T / STEP)
    slot = np.minimum((t / STEP).astype(np.int64), nslot - 1)
    hbin = (((t + t0) % DAY) / (DAY / NBIN)).astype(np.int64) % NBIN
    slot_bin = ((((np.arange(nslot) + 0.5) * STEP + t0) % DAY) / (DAY / NBIN)).astype(np.int64) % NBIN
    left = T - t
    start_idx, src, gap = candidates(t)
    hc, bexp = busy_marks(t, sp)
    per_species = np.bincount(sp, minlength=NSP).astype(float)

    q = np.where(M > 0, 0.08 / np.maximum(M, 1), 0.0)
    cpar = np.full(NSP, 3.0); gpar = np.full(NSP, 1.0)
    profile = np.repeat((0.6 * per_species / T)[:, None], NBIN, 1)
    lsd = 0.5; pswitch = 1.0 - math.exp(-STEP / 1800.0)
    lev = np.exp(np.linspace(-LOGSPAN, LOGSPAN, NLEV))
    if start == "dispersed":                                  # half the mass at 0, the rest uniform
        w = np.ones(NG); w[0] = NG - 1.0
    else:                                                     # near-constant salience (used by a control only)
        w = np.exp(-0.5 * ((NUGRID - 1.0) / 0.1) ** 2) + 1e-6
    w /= w.sum()
    cause = np.zeros(n, np.int64); parent = np.full(n, -1, np.int64); route = np.full(n, -1, np.int64)
    ans = np.zeros((n, NSP), np.int64)
    path = np.zeros((NSP, nslot), np.int64)
    panswer = np.zeros(n)
    tail = np.nonzero(left < REACH)[0]
    frac = inside_share(left, sp, cpar, gpar, tail)
    trace = []
    for it in range(sweeps):
        prior = np.exp(-0.5 * (np.log(lev) / lsd) ** 2); prior /= prior.sum()
        sw, ss, nd = sample_levels(sp, slot, cause == 0, profile, slot_bin, nslot, lev, prior, pswitch,
                                   rng.random((NSP, nslot)), rng.random((NSP, nslot)), path)
        logw = np.log(np.maximum(w, 1e-300))
        tab = ratio_table(q, M, logw, NUGRID)
        gibbs_sweep(sp, t, slot, hbin, start_idx, src, gap, lev, path, profile, q, M, cpar, gpar, cause, parent, route,
                    ans, frac, logw, NUGRID, tab, rng.random(n), panswer, hc, bexp, nind)
        # ---- M-step
        lsd = max(float(math.sqrt(ss / nd)), 1e-3); pswitch = min(max(sw / ((nslot - 1) * NSP), 1e-6), 0.5)
        spont = cause == 0
        num = np.zeros((NSP, NBIN)); np.add.at(num, (sp[spont], hbin[spont]), 1.0)
        den = np.zeros((NSP, NBIN))
        for i in range(NSP):
            np.add.at(den[i], slot_bin, lev[path[i]] * STEP)
        profile = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        # songs whose delay law lies wholly inside the record differ only by (species, answer counts): run the EM of the
        # salience law on those patterns with their multiplicities (exactly equal to the song-by-song EM)
        cens = frac < 1.0
        key = ((sp * 64 + ans[:, 0]) * 64 + ans[:, 1]) * 64 + ans[:, 2]
        key = np.where(cens, -1 - np.arange(n), key)              # every censored song is its own pattern
        ukey, first, inv, mult = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
        LL = loglik_rows(sp[first], ans[first], frac[first], q, M, NUGRID)
        LL = np.where(LL < -1e299, -np.inf, LL)
        for _ in range(INNER):
            P = LL + np.log(np.maximum(w, 1e-300))[None, :]
            P -= P.max(1, keepdims=True); np.exp(P, out=P); P /= P.sum(1, keepdims=True)
            w = (mult[:, None] * P).sum(0) / n
        qmax = PCAP / NUGRID[np.nonzero(w > 1e-5)[0].max()]
        Pfull = P[inv]                                          # posterior of every song
        for i in range(NSP):
            for j in range(NSP):
                sel = sp == j
                q[i, j] = binomial_q(ans[sel, i], M[i, j], Pfull[sel], frac[sel], qmax) if M[i, j] > 0 else 0.0
        enu = Pfull @ NUGRID
        isans = cause == 1; pa = parent[isans]
        rk = route[isans]
        lower = np.where(rk >= 0, np.maximum(t[np.maximum(rk, 0)] - t[pa], 0.0), -1.0)   # held: intended in (t_hold, t_k)
        for j in range(NSP):
            sel = sp[pa] == j
            if sel.sum() < 5:
                continue
            cj = sp == j
            cut = cj & (left < REACH)
            res = minimize(neg_delay_ll, np.log([cpar[j], gpar[j]]),
                           args=(t[isans][sel] - t[pa][sel], lower[sel], left[cut], enu[cut],
                                 float(enu[cj & ~cut].sum())),
                           method="L-BFGS-B", bounds=[np.log(C_BOUNDS), np.log(G_BOUNDS)], options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        frac = inside_share(left, sp, cpar, gpar, tail)
        mean = float(w @ NUGRID)
        trace.append((M * q * mean, np.bincount(sp, weights=panswer, minlength=NSP) / per_species,
                      float(w @ NUGRID ** 2) / mean ** 2 - 1.0))
        if time.time() - t_start > budget and it >= 99:
            break
    if os.environ.get("LPD_DUMP"):                           # development diagnostics only
        np.savez(os.environ["LPD_DUMP"], cause=cause, parent=parent, order=order, route=route, q=q, M=M, cpar=cpar, gpar=gpar, w=w)
    half = trace[len(trace) // 2:]
    A = sum(x[0] for x in half) / len(half)
    f = sum(x[1] for x in half) / len(half)
    V = sum(x[2] for x in half) / len(half)
    return dict(A=A, f=f, V=V, sweeps=len(trace), c=cpar.tolist(), gamma=gpar.tolist(),
                seconds=time.time() - t_start)


def estimate(data_dir):
    est = fit(data_dir)
    A = np.where(est["A"] < 1e-4, 0.0, est["A"])
    f = np.clip(est["f"], 0.0, 1.0)
    return {"response_matrix": [[float(x) for x in row] for row in A.round(6)],
            "response_fraction": [float(x) for x in f.round(6)],
            "salience_variance": float(round(max(est["V"], 0.0), 6))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = estimate(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)
