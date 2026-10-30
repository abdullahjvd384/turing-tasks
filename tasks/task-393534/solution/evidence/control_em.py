"""Prototype EM fits for the kill test (continuous record, regions 0..2).

modes:
  plain   : Hawkes + hidden Markov-jump level + hourly time-of-day profile (the #381730 reference
            adapted to a continuous record): the natural expert method, no common-mode term.
  cm      : plain + common-mode followers: an event may be a follower of a BACKGROUND event j
            within W s (mean field: weight B[i, c_j] h(lag) r_j); followers are initiating.
  censor  : plain, but pairs with lag <= W are not allowed as propagation; A corrected by the
            kernel mass beyond W; f from A (expected propagated count / n).
usage: python em.py <data_dir> <mode> [W]
"""
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numba
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.optimize import minimize

numba.set_num_threads(2)
D = 3
L_CUT = 600.0
DAY = 86400.0
DT = 60.0
K = 24
Q = 41
LOG_RANGE = 3.0
LAG_EDGES = np.concatenate([[0.0], np.logspace(np.log10(0.005), np.log10(L_CUT), 300)])
NB = len(LAG_EDGES) - 1
NCHUNK = 64
HB = 8
KB = [(np.log(2.0), np.log(20.0)), (np.log(0.4), np.log(0.9))] if os.environ.get("BOUNDED", "1") == "1" else [(np.log(0.05), np.log(300.0)), (np.log(0.05), np.log(5.0))]


@njit(cache=False)
def make_pairs(t):
    N = t.shape[0]
    kptr = np.zeros(N + 1, np.int64); ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        kptr[k + 1] = kptr[k] + (k - ptr)
    pl = np.zeros(kptr[N], np.int64); lag = np.zeros(kptr[N])
    idx = 0; ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        for l in range(ptr, k):
            pl[idx] = l; lag[idx] = t[k] - t[l]; idx += 1
    return kptr, pl, lag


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
def masses(c, cb, cpar, gpar, lo):
    M = np.zeros(D)
    for l in range(c.shape[0]):
        j = c[l]
        M[j] += max(gcdf(cb[l], cpar[j], gpar[j]) - gcdf(lo, cpar[j], gpar[j]), 0.0)
    return M


@njit(cache=False, parallel=True)
def excite(c, kptr, pl, lag, A, cpar, gpar, lo):
    N = c.shape[0]; e = np.zeros(N)
    for k in prange(N):
        v = 0.0
        for p in range(kptr[k], kptr[k + 1]):
            if lag[p] > lo:
                j = c[pl[p]]
                v += A[c[k], j] * gdens(lag[p], cpar[j], gpar[j])
        e[k] = v
    return e


@njit(cache=False, parallel=True)
def follow(c, kptr, pl, lag, B, h, W, rprev):
    N = c.shape[0]; f = np.zeros(N); hw = W / h.shape[0]
    for k in prange(N):
        v = 0.0
        for p in range(kptr[k], kptr[k + 1]):
            if lag[p] <= W and lag[p] > 0.0:
                l = pl[p]; b = min(int(lag[p] / hw), h.shape[0] - 1)
                v += B[c[k], c[l]] * h[b] / hw * rprev[l]
        f[k] = v
    return f


@njit(cache=False, parallel=True)
def pair_stats(c, kptr, pl, lag, lagbin, A, cpar, gpar, zeta, lo, B, h, W, rprev):
    N = c.shape[0]
    Tc = np.zeros((NCHUNK, D, D)); Hc = np.zeros((NCHUNK, D, NB)); Sc = np.zeros((NCHUNK, D, NB))
    Fc = np.zeros((NCHUNK, D, D)); Gc = np.zeros((NCHUNK, h.shape[0])); Ec = np.zeros((NCHUNK, N // NCHUNK + 2))
    exc = np.zeros(N)
    size = (N + NCHUNK - 1) // NCHUNK; hw = W / h.shape[0]
    for ch in prange(NCHUNK):
        for k in range(ch * size, min(N, (ch + 1) * size)):
            i = c[k]; ek = 0.0
            for p in range(kptr[k], kptr[k + 1]):
                l = pl[p]; j = c[l]
                if lag[p] > lo:
                    rho = A[i, j] * gdens(lag[p], cpar[j], gpar[j]) * zeta[k]
                    Tc[ch, i, j] += rho; Hc[ch, j, lagbin[p]] += rho; Sc[ch, j, lagbin[p]] += rho * lag[p]
                    ek += rho
                if W > 0.0 and lag[p] <= W and lag[p] > 0.0:
                    b = min(int(lag[p] / hw), h.shape[0] - 1)
                    fr = B[i, j] * h[b] / hw * rprev[l] * zeta[k]
                    Fc[ch, i, j] += fr; Gc[ch, b] += fr
            exc[k] = ek
    return Tc.sum(axis=0), Hc.sum(axis=0), Sc.sum(axis=0), Fc.sum(axis=0), Gc.sum(axis=0), exc


@njit(cache=False)
def kernel_obj(x, hist, lagmean, Tj, j_sel, c, cb, lo):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for b in range(hist.shape[0]):
        if hist[b] > 0:
            v += hist[b] * np.log(max(gdens(lagmean[b], cc, gg), 1e-300))
    M = 0.0
    for l in range(c.shape[0]):
        if c[l] == j_sel:
            M += max(gcdf(cb[l], cc, gg) - gcdf(lo, cc, gg), 0.0)
    return -(v - Tj * np.log(M))


@njit(cache=False, parallel=True)
def level_posterior(c, binidx, step, e, phi, sbin, nsteps, Lq, lw, p):
    N = c.shape[0]; Qn = Lq.shape[0]
    pri = np.exp(lw); logL = np.log(Lq)
    logem = np.zeros((D, nsteps, Qn))
    for n in range(N):
        i = c[n]; ph = phi[i, binidx[n]]
        for q in range(Qn):
            logem[i, step[n], q] += np.log(Lq[q] * ph + e[n])
    post = np.zeros((D, nsteps, Qn)); EL = np.zeros((D, nsteps))
    ch_jump = np.zeros(D); ch_ss2 = np.zeros(D); ch_ll = np.zeros(D)
    for i in prange(D):
        em = np.zeros((nsteps, Qn)); al = np.zeros((nsteps, Qn)); be = np.zeros((nsteps, Qn))
        ll = 0.0; jumps = 0.0; ss2 = 0.0
        for t in range(nsteps):
            Ph = phi[i, sbin[t]] * DT
            mx = -1e300
            for q in range(Qn):
                v = logem[i, t, q] - Lq[q] * Ph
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
        for t in range(1, nsteps):
            tot = 0.0
            for q in range(Qn):
                al[t, q] = ((1.0 - p) * al[t - 1, q] + p * pri[q]) * em[t, q]; tot += al[t, q]
            for q in range(Qn):
                al[t, q] /= tot
            ll += np.log(tot)
        for q in range(Qn):
            be[nsteps - 1, q] = 1.0
        for t in range(nsteps - 2, -1, -1):
            Wt = 0.0; stay = 0.0
            for q in range(Qn):
                w = em[t + 1, q] * be[t + 1, q]
                Wt += pri[q] * w; stay += al[t, q] * w
            jmp = p * Wt; stay *= (1.0 - p)
            pj = jmp / (jmp + stay)
            jumps += pj
            tot = 0.0
            for q in range(Qn):
                w = em[t + 1, q] * be[t + 1, q]
                ss2 += pj * pri[q] * w / Wt * logL[q] ** 2
                be[t, q] = (1.0 - p) * w + p * Wt; tot += be[t, q]
            for q in range(Qn):
                be[t, q] /= tot
        for t in range(nsteps):
            tot = 0.0
            for q in range(Qn):
                post[i, t, q] = al[t, q] * be[t, q]; tot += post[i, t, q]
            v = 0.0
            for q in range(Qn):
                post[i, t, q] /= tot
                v += post[i, t, q] * Lq[q]
            EL[i, t] = v
        for q in range(Qn):
            ss2 += post[i, 0, q] * logL[q] ** 2
        ch_jump[i] = jumps; ch_ss2[i] = ss2; ch_ll[i] = ll
    zeta = np.zeros(N); r = np.zeros(N)
    for n in prange(N):
        i = c[n]; ph = phi[i, binidx[n]]; s = step[n]
        z = 0.0; eta = 0.0
        for q in range(Qn):
            den = Lq[q] * ph + e[n]
            z += post[i, s, q] / den; eta += post[i, s, q] * Lq[q] / den
        zeta[n] = z; r[n] = eta * ph
    jumps = ch_jump.sum()
    return r, zeta, EL, jumps, ch_ss2.sum(), jumps + D, ch_ll.sum()


def fit(data_dir, mode="plain", W=2.0, iters=300, tol=0.05):
    ev = pd.read_csv(f"{data_dir}/events.csv")
    t = ev["time"].to_numpy(float); c = ev["region"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    T = np.ceil(t.max() / DAY) * DAY
    nsteps = int(T / DT)
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = ((t % DAY) / 3600.0).astype(np.int64) % K
    sbin = (((np.arange(nsteps) + 0.5) * DT % DAY) / 3600.0).astype(np.int64) % K
    cb = T - t
    kptr, pl, lag = make_pairs(t)
    lagbin = np.minimum(np.searchsorted(LAG_EDGES, lag, side="right") - 1, NB - 1)
    lo = W if mode == "censor" else 0.0
    Wcm = W if mode == "cm" else 0.0
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.05); cpar = np.full(D, 3.0); gpar = np.full(D, 0.6)
    B = np.full((D, D), 0.05) if mode == "cm" else np.zeros((D, D)); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.5 * n / T)[:, None], K, 1)
    sigma = 0.5; p = 1.0 - np.exp(-DT / 1800.0)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    ntrans = (nsteps - 1) * D
    r = np.full(len(t), 0.5)
    ll_prev = -np.inf
    for it in range(iters):
        e = excite(c, kptr, pl, lag, A, cpar, gpar, lo)
        if mode == "cm":
            e = e + follow(c, kptr, pl, lag, B, h, Wcm, r)
        lw = -0.5 * (logL / sigma) ** 2; lw -= np.log(np.sum(np.exp(lw)))
        r_new, zeta, EL, jumps, ss2, ndraw, ll = level_posterior(c, binidx, step, e, phi, sbin, nsteps, Lq, lw, p)
        Mj = masses(c, cb, cpar, gpar, lo)
        ll -= (A * Mj[None, :]).sum() + (B * np.bincount(c, weights=r, minlength=D)[None, :]).sum()
        Tm, hist, lagsum, F, G, exc = pair_stats(c, kptr, pl, lag, lagbin, A, cpar, gpar, zeta, lo, B, h, max(Wcm, 1e-9) if mode == "cm" else 0.0, r)
        sigma = float(np.sqrt(ss2 / ndraw))
        p = min(max(jumps / ntrans, 1e-6), 0.5)
        num = np.zeros((D, K)); np.add.at(num, (c, binidx), r_new)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, EL[i] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        for j in range(D):
            Tj = Tm[:, j].sum()
            if Tj <= 1e-9:
                continue
            lagmean = np.where(hist[j] > 0, lagsum[j] / np.maximum(hist[j], 1e-300), 0.5 * (LAG_EDGES[:-1] + LAG_EDGES[1:]))
            res = minimize(kernel_obj, np.array([np.log(cpar[j]), np.log(gpar[j])]), args=(hist[j], lagmean, Tj, j, c, cb, lo),
                           method="L-BFGS-B", bounds=KB, options={"maxiter": 50})
            cpar[j], gpar[j] = np.exp(res.x)
        Mj = masses(c, cb, cpar, gpar, lo)
        A = Tm / np.maximum(Mj[None, :], 1e-12)
        if mode == "cm":
            lead = np.bincount(c, weights=r, minlength=D)
            B = F / np.maximum(lead[None, :], 1e-12)
            h = np.maximum(G, 1e-12); h /= h.sum()
        r = r_new
        if it > 20 and abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    if mode == "censor":
        Mfull = masses(c, cb, cpar, gpar, 0.0)
        A = A * Mj / np.maximum(Mfull, 1e-12) * 0 + Tm / np.maximum(Mj[None, :], 1e-12)   # A already per full kernel mass
        f = (A * Mfull[None, :]).sum(1) / n
    else:
        f = np.bincount(c, weights=exc, minlength=D) / n
    rho = float(max(abs(np.linalg.eigvals(A))))
    return dict(A=A.round(4).tolist(), rho=rho, f=np.clip(f, 0, 1).round(4).tolist(), c=cpar.round(3).tolist(),
                gamma=gpar.round(3).tolist(), B=np.asarray(B).round(3).tolist(), h=np.asarray(h).round(3).tolist(),
                sigma=sigma, dwell=DT / p, iters=it + 1)


def score(est, truth):
    A = np.asarray(est["A"]); At = np.asarray(truth["A"])
    return dict(maxA=float(np.abs(A - At).max()), drho=est["rho"] - truth["rho"],
                df=(np.asarray(est["f"]) - np.asarray(truth["f"])).round(3).tolist())


if __name__ == "__main__":
    d, mode = sys.argv[1], sys.argv[2]
    W = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    t0 = time.time()
    est = fit(d, mode, W)
    truth = json.load(open(f"{d}/truth.json"))
    sc = score(est, truth)
    rec = dict(data=d, mode=mode, W=W, bounded=os.environ.get("BOUNDED", "1"), secs=round(time.time() - t0, 1), **sc, est=est)
    print(json.dumps(rec))
    with open("results.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
