"""Reference estimator for salience-latency-cascades (task 393445).

Fitted model
------------
  spontaneous calls   rate phi[i, hour] (24 hourly bins per species, the same every day)
  co-evoked bursts    each spontaneous call heads a burst of n >= 0 calls 0-2 s after it; burst-size law
                      p[0..NB], burst-species matrix q[j, i] (row: species of the head) and an 8-bin delay
                      histogram h, all free
  replies             a call of species j with salience nu evokes Poisson(nu A[i, j]) replies of species i,
                      delays from the truncated Lomax density with scale c_j nu^(-beta), tail gamma_j
  salience            nu i.i.d. from a free law on a fixed grid (zero plus 36 log-spaced points on
                      [0.05, 10]); the grid scale trades off with A and c, so the outputs are the
                      scale-free A * E[nu], Var(nu) / E[nu]^2 and beta

Algorithm: Monte Carlo EM with a data-augmentation Gibbs sampler, NOT collapsed over the salience.
State: one cause per call (spontaneous head, burst member of an earlier head within 2 s, reply to an earlier
call within 600 s) and one sampled salience per call. Each sweep
  1. resamples every cause in time order given the current saliences (burst factors are the Janossy ratios
     (n + 1) p[n + 1] / p[n] of the head's burst),
  2. resamples every salience on the grid given the call's replies: Poisson count, the delays of its
     replies under its own salience-scaled kernel, and its reply exposure (end-of-record censoring included),
  3. M-step: salience law = average grid posterior (nonparametric EM step), A from the reply counts and the
     posterior-mean exposures, burst laws and hourly rates from the current causes, and (c, gamma, beta)
     jointly by maximum likelihood of the current reply assignment with each evoking call's salience
     INTEGRATED over the grid law (not conditioned on its sampled value: conditioning lets the chain drift
     along the c nu^-beta ridge); refitted every sweep for 40 sweeps, then every KERNEL_EVERY-th sweep.
Estimates average the second half of the sweeps. A wall-time guard (TIME_LIMIT) ends the sweeps early on a
slow machine.

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

NS = 3
HORIZON = 600.0          # longest reply delay (s)
MIN_LAT = 0.5            # shortest reply delay (s)
SPAN = HORIZON - MIN_LAT # support of the delay beyond MIN_LAT
BURST_W = 2.0            # co-evoked window (s)
HBINS = 8
NB = 10                  # largest burst size modelled
HOURS = 24
GRID = np.r_[0.0, np.geomspace(0.05, 10.0, 36)]
C_BOUNDS = (2.0, 20.0)
G_BOUNDS = (0.7, 1.5)
B_BOUNDS = (0.0, 1.0)
SWEEPS = 400
KERNEL_EVERY = 2        # after sweep 40 the delay parameters are refitted every KERNEL_EVERY sweeps
TIME_LIMIT = 540.0


# ------------------------------------------------------------------------------------------------- kernels
# s is always the delay beyond MIN_LAT (support [0, SPAN])
@njit(cache=False)
def lomax_logpdf(s, a, g):
    z = 1.0 - (1.0 + SPAN / a) ** (-g)
    return math.log(g / a / z) - (1.0 + g) * math.log1p(s / a)


@njit(cache=False)
def lomax_cdf(s, a, g):
    if s >= SPAN:
        return 1.0
    if s <= 0.0:
        return 0.0
    z = 1.0 - (1.0 + SPAN / a) ** (-g)
    return (1.0 - (1.0 + s / a) ** (-g)) / z


# ---------------------------------------------------------------------------------------- candidate parents
@njit(cache=False)
def window_starts(t):
    """first[k] = smallest index l with t[k] - t[l] <= HORIZON."""
    n = t.shape[0]
    first = np.empty(n, np.int64)
    lo = 0
    for k in range(n):
        while t[k] - t[lo] > HORIZON:
            lo += 1
        first[k] = lo
    return first


# ------------------------------------------------------------------------------------------- cause sweep
@njit(cache=False)
def sweep_causes(t, sp, hour, first, phi, A, cs, gs, beta, pb, qb, hb, nu, cause, src, nburst, nrep, rnd):
    """cause: 0 spontaneous head, 1 burst member (src = head), 2 reply (src = evoking call)."""
    n = t.shape[0]
    hw = BURST_W / HBINS
    ratio = np.zeros(NB + 1)
    for m in range(NB):
        ratio[m] = (m + 1) * pb[m + 1] / max(pb[m], 1e-300)
    # per-source reply factor nu * gamma / (a z) and scale a = c nu^(-beta)
    fac = np.zeros(n)
    scl = np.ones(n)
    for l in range(n):
        if nu[l] > 0.0:
            j = sp[l]
            a = cs[j] * nu[l] ** (-beta)
            z = 1.0 - (1.0 + SPAN / a) ** (-gs[j])
            scl[l] = a
            fac[l] = nu[l] * gs[j] / (a * z)
    wts = np.empty(8192)
    knd = np.empty(8192, np.int64)
    who = np.empty(8192, np.int64)
    for k in range(n):
        if cause[k] == 0 and nburst[k] > 0:
            continue                      # a head keeps its burst members; they move first
        if cause[k] == 1:
            nburst[src[k]] -= 1
        elif cause[k] == 2:
            nrep[src[k]] -= 1
        i = sp[k]
        wts[0] = phi[i, hour[k]] * pb[0]
        knd[0] = 0
        who[0] = -1
        tot = wts[0]
        m = 1
        for l in range(first[k], k):
            if m > 8190:
                break
            lag = t[k] - t[l]
            j = sp[l]
            if fac[l] > 0.0 and lag >= MIN_LAT:
                w = A[i, j] * fac[l] * (1.0 + (lag - MIN_LAT) / scl[l]) ** (-(1.0 + gs[j]))
                wts[m] = w; knd[m] = 2; who[m] = l; tot += w; m += 1
            if cause[l] == 0 and 0.0 < lag <= BURST_W and nburst[l] < NB:
                b = min(int(lag / hw), HBINS - 1)
                w = ratio[nburst[l]] * qb[j, i] * hb[b] / hw
                wts[m] = w; knd[m] = 1; who[m] = l; tot += w; m += 1
        x = rnd[k] * tot
        acc = 0.0
        pick = m - 1
        for r in range(m):
            acc += wts[r]
            if x <= acc:
                pick = r
                break
        cause[k] = knd[pick]
        src[k] = who[pick]
        if knd[pick] == 1:
            nburst[who[pick]] += 1
        elif knd[pick] == 2:
            nrep[who[pick]] += 1


# --------------------------------------------------------------------------------------- salience sweep
@njit(cache=False)
def sweep_salience(t, sp, tail, cs, gs, beta, colsum, logpi, grid, kid_ptr, kid_idx, nu, rnd, post_sum, expo):
    """Draw every call's salience from its grid posterior; accumulate the posterior (law update) and the
    posterior-mean reply exposure nu * G(tail) per call (A update)."""
    n = t.shape[0]
    G = grid.shape[0]
    lw = np.empty(G)
    # per (species, grid point): kernel scale and log normalising constant of the reply-delay density
    a_tab = np.ones((NS, G))
    c_tab = np.zeros((NS, G))
    for j in range(NS):
        for g in range(1, G):
            a = cs[j] * grid[g] ** (-beta)
            a_tab[j, g] = a
            c_tab[j, g] = math.log(gs[j] / a / (1.0 - (1.0 + SPAN / a) ** (-gs[j])))
    # calls without replies and a complete 600-s window share one posterior per species
    base_w = np.zeros((NS, G))
    base_e = np.zeros(NS)
    for j in range(NS):
        mx = -1e300
        for g in range(G):
            lw[g] = logpi[g] - grid[g] * colsum[j]
            if lw[g] > mx:
                mx = lw[g]
        tot = 0.0
        for g in range(G):
            base_w[j, g] = math.exp(lw[g] - mx)
            tot += base_w[j, g]
        for g in range(G):
            base_w[j, g] /= tot
            base_e[j] += base_w[j, g] * grid[g]
    n_base = np.zeros(NS)
    for l in range(n):
        j = sp[l]
        nk = kid_ptr[l + 1] - kid_ptr[l]
        if nk == 0 and tail[l] >= HORIZON:
            n_base[j] += 1.0
            x = rnd[l]
            acc = 0.0
            pick = G - 1
            for g in range(G):
                acc += base_w[j, g]
                if x <= acc:
                    pick = g
                    break
            nu[l] = grid[pick]
            expo[l] = base_e[j]
            continue
        mx = -1e300
        for g in range(G):
            v = grid[g]
            if v == 0.0:
                lw[g] = logpi[g] if nk == 0 else -1e300
            else:
                a = a_tab[j, g]
                s = logpi[g] + nk * (math.log(v) + c_tab[j, g]) - v * colsum[j] * lomax_cdf(tail[l] - MIN_LAT, a, gs[j])
                for r in range(kid_ptr[l], kid_ptr[l + 1]):
                    s -= (1.0 + gs[j]) * math.log1p((t[kid_idx[r]] - t[l] - MIN_LAT) / a)
                lw[g] = s
            if lw[g] > mx:
                mx = lw[g]
        tot = 0.0
        for g in range(G):
            lw[g] = math.exp(lw[g] - mx)
            tot += lw[g]
        x = rnd[l] * tot
        acc = 0.0
        pick = G - 1
        e = 0.0
        for g in range(G):
            w = lw[g] / tot
            post_sum[g] += w
            if grid[g] > 0.0:
                e += w * grid[g] * lomax_cdf(tail[l] - MIN_LAT, cs[j] * grid[g] ** (-beta), gs[j])
            if pick == G - 1:
                acc += lw[g]
                if x <= acc:
                    pick = g
        nu[l] = grid[pick]
        expo[l] = e
    for j in range(NS):                    # posterior mass of the shared no-reply posterior
        for g in range(G):
            post_sum[g] += n_base[j] * base_w[j, g]


# ------------------------------------------------------------------------------------ delay likelihood
@njit(cache=False)
def marginal_nll(x, par_sp, par_n, kid_ptr, lag, logpi, grid, colsum):
    """Negative log-likelihood of the reply delays and counts of every call that has replies, with that call's
    salience integrated out over the grid law (the salience is not conditioned on), and its gradient in
    x = (ln c_0..2, ln gamma_0..2, beta). lag: delays beyond MIN_LAT, grouped by evoking call (kid_ptr)."""
    beta = x[6]
    G = grid.shape[0]
    la = np.empty((NS, G)); lz = np.empty((NS, G)); ez = np.empty((NS, G)); zz = np.empty((NS, G))
    for j in range(NS):
        g = math.exp(x[3 + j])
        for q in range(1, G):
            a = math.exp(x[j] - beta * math.log(grid[q]))
            la[j, q] = a
            lz[j, q] = math.log1p(SPAN / a)
            ez[j, q] = math.exp(-g * lz[j, q])
            zz[j, q] = 1.0 - ez[j, q]
    tot = 0.0
    grad = np.zeros(7)
    lw = np.empty(G); du_s = np.empty(G); dv_s = np.empty(G)
    for p in range(par_sp.shape[0]):
        j = par_sp[p]
        n = par_n[p]
        g = math.exp(x[3 + j])
        # grid points whose prior part is negligible for this call are skipped (weight below e^-40)
        top = -1e300
        for q in range(1, G):
            v = logpi[q] + n * math.log(grid[q]) - grid[q] * colsum[j]
            if v > top:
                top = v
        mx = -1e300
        for q in range(1, G):
            lw[q] = -1e300
            if logpi[q] + n * math.log(grid[q]) - grid[q] * colsum[j] < top - 40.0:
                continue
            a = la[j, q]
            ha = SPAN / a
            s = logpi[q] + n * (math.log(grid[q]) + math.log(g / a / zz[j, q])) - grid[q] * colsum[j]
            du = n * (-1.0 + g * ha / (1.0 + ha) * ez[j, q] / zz[j, q])
            dv = n * (1.0 - g * lz[j, q] * ez[j, q] / zz[j, q])
            for r in range(kid_ptr[p], kid_ptr[p + 1]):
                sa = lag[r] / a
                l1 = math.log1p(sa)
                s -= (1.0 + g) * l1
                du += (1.0 + g) * sa / (1.0 + sa)
                dv -= g * l1
            lw[q] = s; du_s[q] = du; dv_s[q] = dv
            if s > mx:
                mx = s
        z = 0.0
        for q in range(1, G):
            if lw[q] <= -1e299:
                lw[q] = 0.0
                du_s[q] = 0.0
                dv_s[q] = 0.0
                continue
            lw[q] = math.exp(lw[q] - mx)
            z += lw[q]
        tot -= mx + math.log(z)
        for q in range(1, G):
            w = lw[q] / z
            grad[j] -= w * du_s[q]
            grad[3 + j] -= w * dv_s[q]
            grad[6] += w * du_s[q] * math.log(grid[q])
    return tot, grad


def fit_delays(t, sp, kid_ptr, kid_idx, logpi, colsum, cs, gs, beta):
    """(c, gamma, beta) maximising the salience-marginal likelihood of the current reply assignment."""
    nk = np.diff(kid_ptr)
    par = np.nonzero(nk > 0)[0]
    ptr = np.r_[0, np.cumsum(nk[par])].astype(np.int64)
    srcs = np.repeat(par, nk[par])
    lag = t[kid_idx] - t[srcs] - MIN_LAT
    x0 = np.r_[np.log(cs), np.log(gs), min(max(beta, B_BOUNDS[0]), B_BOUNDS[1])]
    bnds = [(math.log(C_BOUNDS[0]), math.log(C_BOUNDS[1]))] * 3 + \
           [(math.log(G_BOUNDS[0]), math.log(G_BOUNDS[1]))] * 3 + [B_BOUNDS]
    res = minimize(marginal_nll, x0, args=(sp[par], nk[par].astype(np.int64), ptr, lag, logpi, GRID, colsum),
                   method="L-BFGS-B", jac=True, bounds=bnds, options={"maxiter": 8})
    return np.exp(res.x[:3]), np.exp(res.x[3:6]), float(res.x[6])


# -------------------------------------------------------------------------------------------------- driver
def hour_exposure(t0, t1):
    """Seconds of the record falling in each hour-of-day bin."""
    expo = np.zeros(HOURS)
    cur = t0
    while cur < t1:
        nxt = min((math.floor(cur / 3600.0) + 1) * 3600.0, t1)
        expo[int((cur % 86400.0) // 3600.0) % HOURS] += nxt - cur
        cur = nxt
    return expo


def run(data_dir, seed=0, sweeps=SWEEPS, init=None):
    clock = time.time()
    rng = np.random.default_rng(seed)
    calls = pd.read_csv(os.path.join(data_dir, "calls.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    order = np.argsort(calls["time"].to_numpy(float), kind="stable")
    t = calls["time"].to_numpy(float)[order]
    sp = calls["species"].to_numpy(np.int64)[order]
    n = t.shape[0]
    hour = ((t % 86400.0) // 3600.0).astype(np.int64) % HOURS
    hexp = hour_exposure(t0, t1)
    tail = t1 - t
    first = window_starts(t)

    # starting point: everything spontaneous, salience 1, a wide salience law
    phi = np.repeat((np.bincount(sp, minlength=NS) / (t1 - t0))[:, None], HOURS, 1) * 0.6
    A = np.full((NS, NS), 0.1)
    cs = np.full(NS, 6.0); gs = np.ones(NS); beta = 0.5
    if init is not None:                  # diagnostics only: start from given (c, gamma, beta)
        cs, gs, beta = np.asarray(init[0], float), np.asarray(init[1], float), float(init[2])
    pb = np.r_[0.7, np.full(NB, 0.3 / NB)]
    qb = np.full((NS, NS), 1.0 / NS); hb = np.full(HBINS, 1.0 / HBINS)
    pi = np.where(GRID <= 8.0, 1.0, 0.0); pi[0] = 0.3 * pi[1:].sum(); pi /= pi.sum()
    cause = np.zeros(n, np.int64); src = np.full(n, -1, np.int64)
    nburst = np.zeros(n, np.int64); nrep = np.zeros(n, np.int64)
    nu = np.full(n, GRID[np.argmin(np.abs(GRID - 1.0))])
    hw = BURST_W / HBINS
    hist = []
    for sw in range(sweeps):
        sweep_causes(t, sp, hour, first, phi, A, cs, gs, beta, pb, qb, hb, nu, cause, src, nburst, nrep,
                     rng.uniform(size=n))
        rep = np.nonzero(cause == 2)[0]
        kid_idx = rep[np.argsort(src[rep], kind="stable")]
        kid_ptr = np.r_[0, np.cumsum(np.bincount(src[rep], minlength=n))].astype(np.int64)
        post = np.zeros(GRID.shape[0]); expo = np.zeros(n)
        sweep_salience(t, sp, tail, cs, gs, beta, A.sum(0), np.log(np.maximum(pi, 1e-300)), GRID,
                       kid_ptr, kid_idx, nu, rng.uniform(size=n), post, expo)
        # ---- M-step
        pi = post / post.sum()
        cnt = np.zeros((NS, NS)); np.add.at(cnt, (sp[rep], sp[src[rep]]), 1.0)
        A = cnt / np.maximum(np.bincount(sp, weights=expo, minlength=NS), 1e-12)[None, :]
        if sw < 40 or sw % KERNEL_EVERY == 0:
            cs, gs, beta = fit_delays(t, sp, kid_ptr, kid_idx, np.log(np.maximum(pi, 1e-300)), A.sum(0), cs, gs, beta)
        heads = cause == 0
        num = np.zeros((NS, HOURS)); np.add.at(num, (sp[heads], hour[heads]), 1.0)
        phi = np.maximum(num / np.maximum(hexp, 1.0)[None, :], 1e-12)
        sizes = np.bincount(np.minimum(nburst[heads], NB), minlength=NB + 1).astype(float) + 0.5
        pb = sizes / sizes.sum()
        mem = np.nonzero(cause == 1)[0]
        qc = np.full((NS, NS), 0.5); np.add.at(qc, (sp[src[mem]], sp[mem]), 1.0)
        qb = qc / qc.sum(1, keepdims=True)
        hc = np.bincount(np.minimum(((t[mem] - t[src[mem]]) / hw).astype(np.int64), HBINS - 1),
                         minlength=HBINS).astype(float) + 0.5
        hb = hc / hc.sum()
        mu = float(pi @ GRID)
        hist.append((A * mu, float(pi @ GRID ** 2) / mu ** 2 - 1.0, beta))
        if time.time() - clock > TIME_LIMIT and sw >= 79:
            break
    keep = hist[len(hist) // 2:]
    A_hat = sum(h[0] for h in keep) / len(keep)
    return {"A": A_hat, "V": float(np.mean([h[1] for h in keep])), "beta": float(np.mean([h[2] for h in keep])),
            "sweeps": len(hist), "c": cs.tolist(), "gamma": gs.tolist(), "seconds": time.time() - clock}


def estimate(data_dir, seed=0):
    """The deliverable's answer for one dataset folder (the output contract as a dict)."""
    fit = run(data_dir, seed=seed)
    A = np.where(fit["A"] < 1e-4, 0.0, fit["A"])
    return {"response_matrix": [[round(float(v), 6) for v in row] for row in A],
            "salience_variance": round(max(fit["V"], 0.0), 6),
            "latency_exponent": round(min(max(fit["beta"], B_BOUNDS[0]), B_BOUNDS[1]), 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = estimate(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
