"""Reference estimator for depressing-synapse-coupling: multivariate Hawkes EM for three neurons with

  * the stated response kernels A[i, j] e g_j(s), g_j a truncated Lomax (power law) on [0, 100] ms with unknown
    (c_j, gamma_j), fitted exactly;
  * presynaptic short-term depression: the output of a spike of neuron j is scaled by its efficacy e, a function of
    j's own earlier spikes whose form is not given. The efficacy is modelled nonparametrically by a table over
    history classes of the recorded spike train of neuron j in the 500 ms before the spike:
      class 0   no spike of j in the preceding 500 ms           -> efficacy 1 exactly (the stated fact that pins A)
      class 1   an artifact overlaps that window (history unseen) -> free
      others    (number of spikes 1, 2, 3, 4+) x (age of the latest one: 0-25, 25-75, 75-150, 150-300, 300-500 ms)
                                                                -> free, one value per neuron and class
    A linear Hawkes fit (every efficacy 1) estimates the activity-weighted coupling A * mean(e) instead of A,
    25-50 % too low, and A itself may have a spectral radius above 1 (depression keeps the network stable), so
    the spectral radius is never constrained;
  * a doubly stochastic background mu_i(t) = L_i(t) * profile_i(time in block): a per-neuron within-block profile
    shared by all blocks (piecewise constant, 5-s bins) times a network-state LEVEL L_i(t), a hidden Markov jump
    process (fresh lognormal draw at the block start and at Poisson times; switching rate and log-sd estimated),
    integrated out by a forward-backward recursion on a 50-ms time grid and a 41-point log-level grid;
  * the likelihood restricted to recorded time (blocks minus artifacts), excitation confined to its block.

EM: E-step = level-path posterior (forward-backward) and each spike's parent posterior; M-step = closed form for the
profile, the switching probability, the level log-sd; a 2-parameter maximisation per presynaptic neuron for
(c_j, gamma_j) from a weighted lag histogram; closed-form coordinate ascent for (A, efficacy table).
Approximations (sizes measured in solution/evidence/): spikes inside artifacts are not imputed (their evoked
spikes are attributed to recorded parents or the background), the efficacy within a history class is one value,
and estimated entries below 0.01 are reported as 0.

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import argparse
import json

import numba
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.optimize import minimize

numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))   # 2 CPUs per run

D = 3
L_CUT = 100.0                                    # kernel support (ms)
DT = 50.0                                        # time step of the level recursion (ms)
K = 24                                           # within-block profile bins
Q = 41                                           # grid points of the level posterior
LOG_RANGE = 3.0                                  # level grid: log L in [-3, 3]
LAG_EDGES = np.concatenate([[0.0], np.logspace(np.log10(0.005), np.log10(L_CUT), 300)])
NB = len(LAG_EDGES) - 1
NCHUNK = 64
WIN = 500.0                                      # efficacy is 1 after 500 ms without a spike of the neuron
AGE_EDGES = np.array([0.0, 25.0, 75.0, 150.0, 300.0, WIN + 1e-9])
NA = len(AGE_EDGES) - 1
NCLS = 2 + 4 * NA


# ----------------------------------------------------------------------------- data
def load(data_dir):
    sp = pd.read_csv(f"{data_dir}/spikes.csv")
    blk = pd.read_csv(f"{data_dir}/blocks.csv")
    art = pd.read_csv(f"{data_dir}/artifacts.csv")
    t = sp["time"].to_numpy(float)
    c = sp["neuron"].to_numpy(np.int64)
    order = np.argsort(t, kind="stable")
    t, c = t[order], c[order]
    opens = blk["start"].to_numpy(float); closes = blk["end"].to_numpy(float)
    o = np.argsort(opens); opens, closes = opens[o], closes[o]
    outs = np.asarray(art[["start", "end"]].to_numpy(float)).reshape(-1, 2)
    win, win_blk = [], []                        # recorded windows: each block minus its artifacts
    for s, (a, b) in enumerate(zip(opens, closes)):
        cur = a
        for oa, ob in sorted(tuple(x) for x in outs if x[1] > a and x[0] < b):
            if oa > cur:
                win.append((cur, oa)); win_blk.append(s)
            cur = max(cur, ob)
        if cur < b:
            win.append((cur, b)); win_blk.append(s)
    return t, c, opens, closes, np.asarray(win), np.asarray(win_blk), outs


def comp_offsets(t, opens, win, win_blk):
    """For each spike: offsets [a, b) of the recorded windows after it within its block and kernel support."""
    N = len(t)
    blk = np.searchsorted(opens, t, side="right") - 1
    maxw = max(1, np.bincount(win_blk).max())
    ca = np.zeros((N, maxw)); cb = np.zeros((N, maxw)); cn = np.zeros(N, np.int64)
    by_blk = [np.where(win_blk == s)[0] for s in range(len(opens))]
    for k in range(N):
        w = 0
        for idx in by_blk[blk[k]]:
            a, b = win[idx]
            if b <= t[k]:
                continue
            if a - t[k] >= L_CUT:
                break
            ca[k, w] = max(a, t[k]) - t[k]; cb[k, w] = b - t[k]; w += 1
        cn[k] = w
    return blk, ca, cb, cn


def eff_classes(t, c, blk, outs):
    """History class of every recorded spike (see module docstring)."""
    N = len(t); cls = np.zeros(N, np.int64)
    hist = [[] for _ in range(D)]
    oa, ob = outs[:, 0], outs[:, 1]
    for k in range(N):
        j = c[k]; h = hist[j]
        while h and (t[k] - h[0][0] >= WIN or h[0][1] != blk[k]):
            h.pop(0)
        if np.any((ob > t[k] - WIN) & (oa < t[k])):
            cls[k] = 1
        elif not h:
            cls[k] = 0
        else:
            n = min(len(h), 4); age = t[k] - h[-1][0]
            ab = min(int(np.searchsorted(AGE_EDGES, age, side="right") - 1), NA - 1)
            cls[k] = 2 + (n - 1) * NA + ab
        h.append((t[k], blk[k]))
    return cls


def prep(data_dir):
    t, c, op, cl, win, wb, outs = load(data_dir)
    blk, ca, cb, cn = comp_offsets(t, op, win, wb)
    S = len(op); L = cl[0] - op[0]
    tau = t - op[blk]
    binidx = np.minimum((tau / L * K).astype(np.int64), K - 1)
    nst = int(round(L / DT))
    step = blk * nst + np.minimum((tau / DT).astype(np.int64), nst - 1)
    expo = np.zeros(S * nst)                     # recorded exposure of every level step
    edges = np.arange(nst + 1) * DT
    for (a, b), s in zip(win, wb):
        lo, hi = a - op[s], b - op[s]
        i0 = max(0, int(lo // DT)); i1 = min(nst, int(np.ceil(hi / DT)))
        e = edges[i0:i1 + 1]
        expo[s * nst + i0:s * nst + i1] += np.clip(np.minimum(hi, e[1:]) - np.maximum(lo, e[:-1]), 0, None)
    mids = (edges[:-1] + edges[1:]) / 2
    sbin = np.tile(np.minimum((mids / L * K).astype(np.int64), K - 1), S)
    kptr, pl, lag = make_pairs(t, blk)
    lagbin = np.minimum(np.searchsorted(LAG_EDGES, lag, side="right") - 1, NB - 1)
    cls = eff_classes(t, c, blk, outs)
    return dict(t=t, c=c, binidx=binidx, step=step, expo=expo, sbin=sbin, nst=nst, nsteps=S * nst,
                ca=ca, cb=cb, cn=cn, kptr=kptr, pl=pl, lag=lag, lagbin=lagbin, cls=cls)


@njit(cache=False)
def make_pairs(t, blk):
    """All (child k, parent l) pairs with 0 <= t_k - t_l <= L_CUT inside the same block, grouped by child."""
    N = t.shape[0]
    kptr = np.zeros(N + 1, np.int64); ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        n = 0
        for l in range(ptr, k):
            if blk[l] == blk[k]:
                n += 1
        kptr[k + 1] = kptr[k] + n
    pl = np.zeros(kptr[N], np.int64); lag = np.zeros(kptr[N])
    idx = 0; ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        for l in range(ptr, k):
            if blk[l] == blk[k]:
                pl[idx] = l; lag[idx] = t[k] - t[l]; idx += 1
    return kptr, pl, lag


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
def masses_each(c, ca, cb, cn, cpar, gpar):
    """m[l] = recorded kernel mass after spike l (until its block ends)."""
    N = c.shape[0]; m = np.zeros(N)
    for l in range(N):
        j = c[l]; v = 0.0
        for w in range(cn[l]):
            v += gcdf(cb[l, w], cpar[j], gpar[j]) - gcdf(ca[l, w], cpar[j], gpar[j])
        m[l] = v
    return m


@njit(cache=False, parallel=True)
def excite(c, kptr, pl, lag, A, cpar, gpar, effl):
    """e[k] = evoked intensity at spike k from recorded earlier spikes."""
    N = c.shape[0]; e = np.zeros(N)
    for k in prange(N):
        v = 0.0
        for p in range(kptr[k], kptr[k + 1]):
            l = pl[p]; j = c[l]
            v += A[c[k], j] * effl[l] * gdens(lag[p], cpar[j], gpar[j])
        e[k] = v
    return e


@njit(cache=False, parallel=True)
def pair_stats(c, cls, kptr, pl, lag, lagbin, A, cpar, gpar, zeta, effl):
    """Expected children by (child neuron, parent neuron), by (parent neuron, parent class), lag histograms."""
    N = c.shape[0]
    Tc = np.zeros((NCHUNK, D, D)); Hc = np.zeros((NCHUNK, D, NB)); Sc = np.zeros((NCHUNK, D, NB))
    Wc = np.zeros((NCHUNK, D, NCLS))
    size = (N + NCHUNK - 1) // NCHUNK
    for ch in prange(NCHUNK):
        for k in range(ch * size, min(N, (ch + 1) * size)):
            i = c[k]
            for p in range(kptr[k], kptr[k + 1]):
                l = pl[p]; j = c[l]
                rho = A[i, j] * effl[l] * gdens(lag[p], cpar[j], gpar[j]) * zeta[k]
                Tc[ch, i, j] += rho; Hc[ch, j, lagbin[p]] += rho; Sc[ch, j, lagbin[p]] += rho * lag[p]
                Wc[ch, j, cls[l]] += rho
    return Tc.sum(axis=0), Hc.sum(axis=0), Sc.sum(axis=0), Wc.sum(axis=0)


@njit(cache=False)
def kernel_obj(x, hist, lagmean, Tj, j_sel, c, ca, cb, cn, effl):
    """Negative profile objective for presynaptic neuron j (A[:, j] profiled out):
       sum_b hist_b log g(lagmean_b; c, gamma) - T_j log sum_l e_l M_l(c, gamma)."""
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for b in range(hist.shape[0]):
        if hist[b] > 0:
            v += hist[b] * np.log(max(gdens(lagmean[b], cc, gg), 1e-300))
    M = 0.0
    for l in range(c.shape[0]):
        if c[l] == j_sel:
            mm = 0.0
            for w in range(cn[l]):
                mm += gcdf(cb[l, w], cc, gg) - gcdf(ca[l, w], cc, gg)
            M += effl[l] * mm
    return -(v - Tj * np.log(M))


# ----------------------------------------------------------------------------- E-step: levels
@njit(cache=False, parallel=True)
def level_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, Lq, lw, p):
    """Forward-backward over the level path of every (neuron, block) chain. Transition per step: keep the level
    with prob 1 - p, otherwise draw afresh from the prior weights exp(lw); a fresh draw also starts every block.
    Returns per spike r[k] (posterior probability of a background spike) and zeta[k] = E[1 / (L phi_k + e_k)],
    the posterior mean level per step, the expected number of switches, the expected sum of (log L)^2 over
    fresh draws and their expected number, and the log-likelihood (evoked compensator excluded)."""
    N = c.shape[0]; Qn = Lq.shape[0]; S = nsteps // nst
    pri = np.exp(lw); logL = np.log(Lq)
    logem = np.zeros((D, nsteps, Qn))
    for n in range(N):
        i = c[n]; ph = phi[i, binidx[n]]
        for q in range(Qn):
            logem[i, step[n], q] += np.log(Lq[q] * ph + e[n])
    post = np.zeros((D, nsteps, Qn)); EL = np.zeros((D, nsteps))
    ch_jump = np.zeros(D * S); ch_ss2 = np.zeros(D * S); ch_ll = np.zeros(D * S)
    for ch in prange(D * S):
        i = ch // S; o = (ch % S) * nst
        em = np.zeros((nst, Qn)); al = np.zeros((nst, Qn)); be = np.zeros((nst, Qn))
        ll = 0.0; jumps = 0.0; ss2 = 0.0
        for t in range(nst):
            Ph = phi[i, sbin[o + t]] * expo[o + t]
            mx = -1e300
            for q in range(Qn):
                v = logem[i, o + t, q] - Lq[q] * Ph
                em[t, q] = v
                if v > mx:
                    mx = v
            for q in range(Qn):
                em[t, q] = np.exp(em[t, q] - mx)
            ll += mx
        tot = 0.0
        for q in range(Qn):
            al[0, q] = pri[q] * em[0, q]; tot += al[0, q]
        for q in range(Qn):
            al[0, q] /= tot
        ll += np.log(tot)
        for t in range(1, nst):
            tot = 0.0
            for q in range(Qn):
                al[t, q] = ((1.0 - p) * al[t - 1, q] + p * pri[q]) * em[t, q]; tot += al[t, q]
            for q in range(Qn):
                al[t, q] /= tot
            ll += np.log(tot)
        for q in range(Qn):
            be[nst - 1, q] = 1.0
        for t in range(nst - 2, -1, -1):
            W = 0.0; stay = 0.0
            for q in range(Qn):
                w = em[t + 1, q] * be[t + 1, q]
                W += pri[q] * w; stay += al[t, q] * w
            jmp = p * W; stay *= (1.0 - p)
            pj = jmp / (jmp + stay)
            jumps += pj
            tot = 0.0
            for q in range(Qn):
                w = em[t + 1, q] * be[t + 1, q]
                ss2 += pj * pri[q] * w / W * logL[q] ** 2
                be[t, q] = (1.0 - p) * w + p * W; tot += be[t, q]
            for q in range(Qn):
                be[t, q] /= tot
        for t in range(nst):
            tot = 0.0
            for q in range(Qn):
                post[i, o + t, q] = al[t, q] * be[t, q]; tot += post[i, o + t, q]
            v = 0.0
            for q in range(Qn):
                post[i, o + t, q] /= tot
                v += post[i, o + t, q] * Lq[q]
            EL[i, o + t] = v
        for q in range(Qn):
            ss2 += post[i, o, q] * logL[q] ** 2
        ch_jump[ch] = jumps; ch_ss2[ch] = ss2; ch_ll[ch] = ll
    zeta = np.zeros(N); r = np.zeros(N)
    for n in prange(N):
        i = c[n]; ph = phi[i, binidx[n]]; s = step[n]
        z = 0.0; eta = 0.0
        for q in range(Qn):
            den = Lq[q] * ph + e[n]
            z += post[i, s, q] / den; eta += post[i, s, q] * Lq[q] / den
        zeta[n] = z; r[n] = eta * ph
    jumps = ch_jump.sum()
    return r, zeta, EL, jumps, ch_ss2.sum(), jumps + D * S, ch_ll.sum()


# ----------------------------------------------------------------------------- EM
def fit(P, iters=300, tol=0.05, sigma0=0.4, dwell0=600.0):
    t, c, binidx, step, expo, sbin, nst, nsteps = (P[k] for k in ("t", "c", "binidx", "step", "expo", "sbin", "nst", "nsteps"))
    ca, cb, cn, kptr, pl, lag, lagbin, cls = (P[k] for k in ("ca", "cb", "cn", "kptr", "pl", "lag", "lagbin", "cls"))
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.1); cpar = np.full(D, 3.0); gpar = np.full(D, 0.6)
    eff = np.ones((D, NCLS))
    phi = np.repeat((0.5 * n / expo.sum())[:, None], K, 1)
    sigma = sigma0; p = 1.0 - np.exp(-DT / dwell0)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    ntrans = (nst - 1) * (nsteps // nst) * D
    ll_prev = -np.inf
    for it in range(iters):
        effl = eff[c, cls]
        e = excite(c, kptr, pl, lag, A, cpar, gpar, effl)
        lw = -0.5 * (logL / sigma) ** 2; lw -= np.log(np.sum(np.exp(lw)))
        r, zeta, EL, jumps, ss2, ndraw, ll = level_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, Lq, lw, p)
        ml = masses_each(c, ca, cb, cn, cpar, gpar)
        ll -= np.sum(A[:, c].sum(axis=0) * effl * ml)
        T, hist, lagsum, Wcls = pair_stats(c, cls, kptr, pl, lag, lagbin, A, cpar, gpar, zeta, effl)
        # M-step: level log-sd, switching probability per step, profile
        sigma = float(np.sqrt(ss2 / ndraw))
        p = min(max(jumps / ntrans, 1e-5), 0.5)
        num = np.zeros((D, K)); np.add.at(num, (c, binidx), r)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, EL[i] * expo)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        # M-step: kernel parameters per presynaptic neuron
        for j in range(D):
            Tj = T[:, j].sum()
            if Tj <= 1e-9:
                continue
            lagmean = np.where(hist[j] > 0, lagsum[j] / np.maximum(hist[j], 1e-300), 0.5 * (LAG_EDGES[:-1] + LAG_EDGES[1:]))
            res = minimize(kernel_obj, np.array([np.log(cpar[j]), np.log(gpar[j])]),
                           args=(hist[j], lagmean, Tj, j, c, ca, cb, cn, effl), method="L-BFGS-B",
                           bounds=[(np.log(0.05), np.log(300.0)), (np.log(0.05), np.log(5.0))], options={"maxiter": 50})
            cpar[j], gpar[j] = np.exp(res.x)
        ml = masses_each(c, ca, cb, cn, cpar, gpar)
        # M-step: coordinate ascent on (A, efficacy table), each closed form given the other; class 0 stays 1
        for _ in range(20):
            Mj = np.bincount(c, weights=effl * ml, minlength=D)
            A = T / np.maximum(Mj[None, :], 1e-12)
            colA = A.sum(axis=0)
            den = np.zeros((D, NCLS)); np.add.at(den, (c, cls), colA[c] * ml)
            eff = np.where(den > 1e-9, Wcls / np.maximum(den, 1e-12), 1.0)
            eff[:, 0] = 1.0
            eff = np.clip(eff, 1e-3, 5.0)
            effl = eff[c, cls]
        if it > 20 and abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    f = 1.0 - np.bincount(c, weights=r, minlength=D) / np.maximum(n, 1.0)
    return A, np.clip(f, 0.0, 1.0), dict(ll=float(ll), sigma=sigma, dwell=DT / p, c=cpar, gamma=gpar, iters=it + 1, eff=eff)


def estimate(data_dir):
    P = prep(data_dir)
    A, f, _ = fit(P)
    # Entries below 0.01 are reported as 0: EM keeps every entry positive, and in a non-normal (e.g. feed-forward)
    # matrix a few spurious reverse entries of order 0.003 raise the spectral radius by order 0.03.
    A = np.where(A < 0.01, 0.0, A)
    return {"coupling_matrix": A.round(6).tolist(),
            "evoked_fraction": f.round(6).tolist()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with open(args.output, "w") as fh:
        json.dump(estimate(args.data_dir), fh, indent=1)
