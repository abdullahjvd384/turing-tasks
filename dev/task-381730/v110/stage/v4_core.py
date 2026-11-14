"""FROZEN v4 reference estimator, kept as the core of the block-based controls of v5 (it is the
natural "independent 15-minute blocks" solution and must FAIL on v5 data). Original docstring:

Reference estimator (v4): multivariate Hawkes EM with
  * the stated kernel family: A[i, j] * g_j(s), g_j a truncated Lomax (power law) on [0, 600] s
    with unknown (c_j, gamma_j), fitted exactly;
  * a doubly stochastic background  mu_i(t) = L[cell(t), i] * profile_i(time of day):
    a per-instrument time-of-day profile shared by all sessions (piecewise constant, 15-min
    bins) times an activity LEVEL that is constant on each 15-minute block of each session.
    The levels are treated as RANDOM EFFECTS, iid lognormal with an unknown log-sd, and are
    integrated out of the likelihood (numerical quadrature on a log grid per cell). Treating
    them as free parameters instead (fixed effects, ~1500 of them with ~13 events each)
    gives the Neyman-Scott incidental-parameter bias: the levels absorb part of the
    excitation and the branching ratios come out too low;
  * the likelihood restricted to recorded time (sessions minus outages), excitation reset at
    every close.

EM: E-step = posterior over each cell's level (quadrature) and over each event's parent
(stochastic declustering); M-step = closed form for the profile, the level log-sd and the
branching matrix, and a 2-parameter numerical maximisation per triggering instrument for
(c_j, gamma_j) using a weighted lag histogram as the sufficient statistic.

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import argparse
import json

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

D = 3
L_CUT = 600.0                                    # kernel support (s)
BLOCK = 900.0                                    # activity-level block (s)
K = 26                                           # time-of-day profile bins (15 min)
Q = 81                                           # quadrature points for the level posterior
LOG_RANGE = 3.0                                  # level grid: log L in [-3, 3]
LAG_EDGES = np.concatenate([[0.0], np.logspace(np.log10(0.005), np.log10(L_CUT), 300)])
NB = len(LAG_EDGES) - 1


# ----------------------------------------------------------------------------- data
def load(data_dir):
    ev = pd.read_csv(f"{data_dir}/events.csv")
    ses = pd.read_csv(f"{data_dir}/sessions.csv")
    out = pd.read_csv(f"{data_dir}/outages.csv")
    t = ev["time"].to_numpy(float)
    c = ev["instrument"].to_numpy(np.int64)
    order = np.argsort(t, kind="stable")
    t, c = t[order], c[order]
    opens = ses["open"].to_numpy(float); closes = ses["close"].to_numpy(float)
    outs = [tuple(o) for o in out[["start", "end"]].to_numpy(float)]
    # recorded windows: each session minus the outages inside it
    win, win_sess = [], []
    for s, (a, b) in enumerate(zip(opens, closes)):
        cur = a
        for oa, ob in sorted(o for o in outs if o[1] > a and o[0] < b):
            if oa > cur:
                win.append((cur, oa)); win_sess.append(s)
            cur = max(cur, ob)
        if cur < b:
            win.append((cur, b)); win_sess.append(s)
    return t, c, opens, closes, np.asarray(win), np.asarray(win_sess)


def comp_offsets(t, opens, closes, win, win_sess):
    """For each event: offsets [a, b) of the recorded windows after it, up to its session close."""
    N = len(t)
    sess = np.searchsorted(opens, t, side="right") - 1
    maxw = max(1, np.bincount(win_sess).max())
    ca = np.zeros((N, maxw)); cb = np.zeros((N, maxw)); cn = np.zeros(N, np.int64)
    by_sess = [np.where(win_sess == s)[0] for s in range(len(opens))]
    for k in range(N):
        w = 0
        for idx in by_sess[sess[k]]:
            a, b = win[idx]
            if b <= t[k]:
                continue
            ca[k, w] = max(a, t[k]) - t[k]; cb[k, w] = b - t[k]; w += 1
        cn[k] = w
    return sess, ca, cb, cn


def prep(data_dir, block=BLOCK, K=K):
    t, c, op, cl, win, ws = load(data_dir)
    sess, ca, cb, cn = comp_offsets(t, op, cl, win, ws)
    S = len(op); L = cl[0] - op[0]
    nblk = int(round(L / block))
    tau = t - op[sess]
    binidx = np.minimum((tau / L * K).astype(np.int64), K - 1)
    cell = sess * nblk + np.minimum((tau / block).astype(np.int64), nblk - 1)
    ncell = S * nblk
    cbe = np.zeros((ncell, K))                   # recorded exposure of (cell, profile bin)
    bedges = np.linspace(0, L, K + 1); cedges = np.linspace(0, L, nblk + 1)
    for (a, b), s in zip(win, ws):
        lo, hi = a - op[s], b - op[s]
        for bb in range(nblk):
            c0, c1 = max(lo, cedges[bb]), min(hi, cedges[bb + 1])
            if c1 <= c0:
                continue
            cbe[s * nblk + bb] += np.clip(np.minimum(c1, bedges[1:]) - np.maximum(c0, bedges[:-1]), 0, None)
    pk, pl, lag = make_pairs(t, sess)
    lagbin = np.minimum(np.searchsorted(LAG_EDGES, lag, side="right") - 1, NB - 1)
    return dict(t=t, c=c, sess=sess, binidx=binidx, cell=cell, ncell=ncell, cbe=cbe, K=K, S=S, nblk=nblk,
                ca=ca, cb=cb, cn=cn, pk=pk, pl=pl, lag=lag, lagbin=lagbin)


@njit(cache=False)
def make_pairs(t, sess):
    """All (child k, parent l) pairs with 0 <= t_k - t_l <= L_CUT inside the same session."""
    N = t.shape[0]
    cnt = 0; ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        for l in range(ptr, k):
            if sess[l] == sess[k]:
                cnt += 1
    pk = np.zeros(cnt, np.int64); pl = np.zeros(cnt, np.int64); lag = np.zeros(cnt)
    idx = 0; ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        for l in range(ptr, k):
            if sess[l] == sess[k]:
                pk[idx] = k; pl[idx] = l; lag[idx] = t[k] - t[l]; idx += 1
    return pk, pl, lag


# ----------------------------------------------------------------------------- kernel family
@njit(cache=False)
def gdens(s, cc, gg):
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (gg / cc) * (1.0 + s / cc) ** (-(1.0 + gg)) / z


@njit(cache=False)
def gcdf(s, cc, gg):
    if s >= L_CUT:
        return 1.0
    if s <= 0.0:
        return 0.0
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (1.0 - (1.0 + s / cc) ** (-gg)) / z


@njit(cache=False)
def masses(c, ca, cb, cn, cpar, gpar):
    """M[j] = total recorded kernel mass (until the close) summed over type-j events."""
    N = c.shape[0]; M = np.zeros(D)
    for l in range(N):
        j = c[l]; v = 0.0
        for w in range(cn[l]):
            v += gcdf(cb[l, w], cpar[j], gpar[j]) - gcdf(ca[l, w], cpar[j], gpar[j])
        M[j] += v
    return M


@njit(cache=False)
def excite(c, pk, pl, lag, A, cpar, gpar, N):
    """e[k] = excitation intensity at event k from recorded earlier events."""
    e = np.zeros(N)
    for p in range(pk.shape[0]):
        k = pk[p]; l = pl[p]
        e[k] += A[c[k], c[l]] * gdens(lag[p], cpar[c[l]], gpar[c[l]])
    return e


# ----------------------------------------------------------------------------- E-step
@njit(cache=False)
def cell_posterior(c, binidx, cell, e, phi, Phi, Lq, lw, ncell):
    """Posterior of every cell level on the grid Lq (log prior weights lw), marginal
    log-likelihood of the events, and per-event quantities:
      r[k]   = posterior probability that event k is a background event
      zeta[k] = E_post[ 1 / (L phi_k + e_k) ]  (the parent responsibilities are A g(lag) zeta)
    EL, El2: posterior mean of L and of (log L)^2 per (instrument, cell)."""
    N = c.shape[0]; Qn = Lq.shape[0]
    h = np.zeros((D, ncell, Qn))
    for n in range(N):
        i = c[n]; ph = phi[i, binidx[n]]
        for q in range(Qn):
            h[i, cell[n], q] += np.log(Lq[q] * ph + e[n])
    pi = np.zeros((D, ncell, Qn)); EL = np.zeros((D, ncell)); El2 = np.zeros((D, ncell)); ll = 0.0
    for i in range(D):
        for cc in range(ncell):
            mx = -1e300
            for q in range(Qn):
                h[i, cc, q] += -Lq[q] * Phi[i, cc] + lw[q]
                if h[i, cc, q] > mx:
                    mx = h[i, cc, q]
            s = 0.0
            for q in range(Qn):
                pi[i, cc, q] = np.exp(h[i, cc, q] - mx); s += pi[i, cc, q]
            ll += mx + np.log(s)
            for q in range(Qn):
                pi[i, cc, q] /= s
                EL[i, cc] += pi[i, cc, q] * Lq[q]
                El2[i, cc] += pi[i, cc, q] * np.log(Lq[q]) ** 2
    zeta = np.zeros(N); r = np.zeros(N)
    for n in range(N):
        i = c[n]; ph = phi[i, binidx[n]]; cc = cell[n]
        z = 0.0; eta = 0.0
        for q in range(Qn):
            den = Lq[q] * ph + e[n]
            z += pi[i, cc, q] / den; eta += pi[i, cc, q] * Lq[q] / den
        zeta[n] = z; r[n] = eta * ph
    return r, zeta, EL, El2, ll


@njit(cache=False)
def pair_stats(c, pk, pl, lag, lagbin, A, cpar, gpar, zeta):
    """Expected numbers of children by (child type, parent type) and the weighted lag histogram."""
    T = np.zeros((D, D)); hist = np.zeros((D, NB)); lagsum = np.zeros((D, NB))
    for p in range(pk.shape[0]):
        k = pk[p]; l = pl[p]; i = c[k]; j = c[l]
        rho = A[i, j] * gdens(lag[p], cpar[j], gpar[j]) * zeta[k]
        T[i, j] += rho; hist[j, lagbin[p]] += rho; lagsum[j, lagbin[p]] += rho * lag[p]
    return T, hist, lagsum


@njit(cache=False)
def kernel_obj(x, hist, lagmean, Tj, j_sel, c, ca, cb, cn):
    """Negative profile objective for triggering type j (A[:, j] profiled out):
       sum_b hist_b log g(lagmean_b; c, gamma) - T_j log M_j(c, gamma)."""
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for b in range(hist.shape[0]):
        if hist[b] > 0:
            v += hist[b] * np.log(max(gdens(lagmean[b], cc, gg), 1e-300))
    M = 0.0
    N = c.shape[0]
    for l in range(N):
        if c[l] == j_sel:
            for w in range(cn[l]):
                M += gcdf(cb[l, w], cc, gg) - gcdf(ca[l, w], cc, gg)
    return -(v - Tj * np.log(M))


# ----------------------------------------------------------------------------- EM
def fit(P, iters=600, tol=1e-3, sigma0=0.3):
    t, c, binidx, cell, ncell, cbe, Kb = (P[k] for k in ("t", "c", "binidx", "cell", "ncell", "cbe", "K"))
    ca, cb, cn, pk, pl, lag, lagbin = (P[k] for k in ("ca", "cb", "cn", "pk", "pl", "lag", "lagbin"))
    N = len(t); n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.05); cpar = np.full(D, 3.0); gpar = np.full(D, 0.6)
    phi = np.repeat((0.5 * n / cbe.sum())[:, None], Kb, 1)
    sigma = sigma0
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    ll_prev = -np.inf
    for it in range(iters):
        e = excite(c, pk, pl, lag, A, cpar, gpar, N)
        Phi = phi @ cbe.T                                      # [D, ncell] profile integral per cell
        lw = -0.5 * (logL / sigma) ** 2; lw -= np.log(np.sum(np.exp(lw)))
        r, zeta, EL, El2, ll = cell_posterior(c, binidx, cell, e, phi, Phi, Lq, lw, ncell)
        Mj = masses(c, ca, cb, cn, cpar, gpar)
        ll -= (A * Mj[None, :]).sum()
        T, hist, lagsum = pair_stats(c, pk, pl, lag, lagbin, A, cpar, gpar, zeta)
        # M-step: level log-sd, profile
        sigma = float(np.sqrt(El2.mean()))
        num = np.zeros((D, Kb)); np.add.at(num, (c, binidx), r)
        phi = np.maximum(num / np.maximum(EL @ cbe, 1e-12), 1e-12)
        # M-step: kernel parameters per triggering type, then the branching matrix
        for j in range(D):
            Tj = T[:, j].sum()
            if Tj <= 1e-9:
                continue
            lagmean = np.where(hist[j] > 0, lagsum[j] / np.maximum(hist[j], 1e-300), 0.5 * (LAG_EDGES[:-1] + LAG_EDGES[1:]))
            res = minimize(kernel_obj, np.array([np.log(cpar[j]), np.log(gpar[j])]),
                           args=(hist[j], lagmean, Tj, j, c, ca, cb, cn), method="L-BFGS-B",
                           bounds=[(np.log(0.05), np.log(300.0)), (np.log(0.05), np.log(5.0))], options={"maxiter": 50})
            cpar[j], gpar[j] = np.exp(res.x)
        Mj = masses(c, ca, cb, cn, cpar, gpar)
        A = T / np.maximum(Mj[None, :], 1e-12)
        if it > 20 and abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    f = 1.0 - np.bincount(c, weights=r, minlength=D) / np.maximum(n, 1.0)
    return A, np.clip(f, 0.0, 1.0), dict(ll=ll, sigma=sigma, c=cpar, gamma=gpar, iters=it + 1)


def estimate(data_dir):
    P = prep(data_dir)
    A, f, _ = fit(P)
    A = np.where(A < 1e-4, 0.0, A)
    return {"branching_matrix": A.round(6).tolist(),
            "endogenous_fraction": f.round(6).tolist()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with open(args.output, "w") as fh:
        json.dump(estimate(args.data_dir), fh, indent=1)
