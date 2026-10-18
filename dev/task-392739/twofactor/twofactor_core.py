"""Two-factor background for the contact-centre model (development reference, not shipped yet).

Fresh demand of channel i: phi_i(bin) * C(t) * S_i(t), with C a common Markov-jump level shared by all
channels and S_i a channel-specific Markov-jump level, all independent and exogenous. Everything
else (kernel, excitation, outages, profiles) is the single-level reference's (`base`).

E-step: mean-field over the level paths, q(C) * prod_i q(S_i): alternately a forward-backward over
the common chain of every day (emission = all channels' events, each averaged over its channel's
q(S_i)) and over each channel's specific chain (emission = that channel's events averaged over
q(C)). Event responsibilities use the product posterior. M-step: as in the base reference, plus
separate switching probabilities and log-sds for the common and the specific chains.
"""
import numpy as np
from numba import njit, prange
from scipy.optimize import minimize

import base_core as B                 # the single-level reference (prep, kernel, excitation, M-steps)

QC, QS = 41, 25                       # level grids (common, specific)
LRC, LRS = 3.0, 2.5                   # log-level ranges


@njit(cache=False)
def fb(logem, pri, p):
    """Forward-backward of one Markov-jump chain: keep the level with prob 1 - p, else a fresh draw
    from pri; a fresh draw starts the chain. logem (nst x Q) already includes the compensator.
    Returns the posterior (nst x Q), the expected number of switches, the expected sum of
    (index) weights of fresh draws (for the log-sd), and the log-likelihood."""
    nst, Q = logem.shape
    em = np.empty((nst, Q)); al = np.empty((nst, Q)); be = np.empty((nst, Q)); post = np.empty((nst, Q))
    ll = 0.0
    for t in range(nst):
        mx = -1e300
        for q in range(Q):
            if logem[t, q] > mx:
                mx = logem[t, q]
        for q in range(Q):
            em[t, q] = np.exp(logem[t, q] - mx)
        ll += mx
    tot = 0.0
    for q in range(Q):
        al[0, q] = pri[q] * em[0, q]; tot += al[0, q]
    for q in range(Q):
        al[0, q] /= tot
    ll += np.log(tot)
    for t in range(1, nst):
        tot = 0.0
        for q in range(Q):
            al[t, q] = ((1.0 - p) * al[t - 1, q] + p * pri[q]) * em[t, q]; tot += al[t, q]
        for q in range(Q):
            al[t, q] /= tot
        ll += np.log(tot)
    for q in range(Q):
        be[nst - 1, q] = 1.0
    fresh = np.zeros(Q)                          # expected weights of fresh draws per grid point
    jumps = 0.0
    for t in range(nst - 2, -1, -1):
        W = 0.0; stay = 0.0
        for q in range(Q):
            w = em[t + 1, q] * be[t + 1, q]
            W += pri[q] * w; stay += al[t, q] * w
        jmp = p * W; stay *= (1.0 - p)
        pj = jmp / (jmp + stay)
        jumps += pj
        tot = 0.0
        for q in range(Q):
            w = em[t + 1, q] * be[t + 1, q]
            fresh[q] += pj * pri[q] * w / W
            be[t, q] = (1.0 - p) * w + p * W; tot += be[t, q]
        for q in range(Q):
            be[t, q] /= tot
    for t in range(nst):
        tot = 0.0
        for q in range(Q):
            post[t, q] = al[t, q] * be[t, q]; tot += post[t, q]
        for q in range(Q):
            post[t, q] /= tot
    for q in range(Q):
        fresh[q] += post[0, q]
    return post, jumps, fresh, ll


@njit(cache=False, parallel=True)
def common_update(c, step, ph, e, expo, phisum_bin, sbin, ES, postS, Lc, Ls, lwc, pc, nst, S):
    """Forward-backward over the common chain of every day, given q(S_i)."""
    N = c.shape[0]; Qc = Lc.shape[0]; Qs = Ls.shape[0]
    logem = np.zeros((S * nst, Qc))
    for n in range(N):
        s = step[n]; i = c[n]
        for a in range(Qc):
            v = 0.0
            for b in range(Qs):
                v += postS[i, s, b] * np.log(Lc[a] * Ls[b] * ph[n] + e[n])
            logem[s, a] += v
    for s in range(S * nst):                 # compensator: sum_i phi_i * expo * E[S_i]
        comp = 0.0
        for i in range(ES.shape[0]):
            comp += phisum_bin[i, sbin[s]] * expo[s] * ES[i, s]
        for a in range(Qc):
            logem[s, a] -= Lc[a] * comp
    pri = np.exp(lwc)
    post = np.zeros((S * nst, Qc)); jumps = np.zeros(S); fresh = np.zeros((S, Qc)); lls = np.zeros(S)
    for d in prange(S):
        po, jm, fr, ll = fb(logem[d * nst:(d + 1) * nst], pri, pc)
        post[d * nst:(d + 1) * nst] = po; jumps[d] = jm; fresh[d] = fr; lls[d] = ll
    return post, jumps.sum(), fresh.sum(axis=0), lls.sum()


@njit(cache=False, parallel=True)
def specific_update(c, step, ph, e, expo, phi, sbin, EC, postC, Lc, Ls, lws, ps, nst, S, D):
    """Forward-backward over every (day, channel) specific chain, given q(C)."""
    N = c.shape[0]; Qc = Lc.shape[0]; Qs = Ls.shape[0]
    logem = np.zeros((D, S * nst, Qs))
    for n in range(N):
        s = step[n]; i = c[n]
        for b in range(Qs):
            v = 0.0
            for a in range(Qc):
                v += postC[s, a] * np.log(Lc[a] * Ls[b] * ph[n] + e[n])
            logem[i, s, b] += v
    for i in range(D):
        for s in range(S * nst):
            comp = phi[i, sbin[s]] * expo[s] * EC[s]
            for b in range(Qs):
                logem[i, s, b] -= Ls[b] * comp
    pri = np.exp(lws)
    post = np.zeros((D, S * nst, Qs)); jumps = np.zeros(D * S); fresh = np.zeros((D * S, Qs)); lls = np.zeros(D * S)
    for k in prange(D * S):
        i = k // S; d = k % S
        po, jm, fr, ll = fb(logem[i, d * nst:(d + 1) * nst], pri, ps)
        post[i, d * nst:(d + 1) * nst] = po; jumps[k] = jm; fresh[k] = fr; lls[k] = ll
    return post, jumps.sum(), fresh.sum(axis=0), lls.sum()


@njit(cache=False, parallel=True)
def responsibilities(c, step, ph, e, postC, postS, Lc, Ls):
    N = c.shape[0]; Qc = Lc.shape[0]; Qs = Ls.shape[0]
    r = np.zeros(N); zeta = np.zeros(N)
    for n in prange(N):
        s = step[n]; i = c[n]; z = 0.0; eta = 0.0
        for a in range(Qc):
            for b in range(Qs):
                w = postC[s, a] * postS[i, s, b]
                lv = Lc[a] * Ls[b]
                den = lv * ph[n] + e[n]
                z += w / den; eta += w * lv / den
        zeta[n] = z; r[n] = eta * ph[n]
    return r, zeta


def _log_prior(logL, sigma):
    lw = -0.5 * (logL / sigma) ** 2
    return lw - np.log(np.sum(np.exp(lw)))


def fit(P, iters=200, tol=0.05, inner=2):
    D, K, DT = B.D, B.K, B.DT
    c, binidx, step, expo, sbin, nst, nsteps = (P[k] for k in ("c", "binidx", "step", "expo", "sbin", "nst", "nsteps"))
    ca, cb, cn, kptr, pl, lag, lagbin = (P[k] for k in ("ca", "cb", "cn", "kptr", "pl", "lag", "lagbin"))
    S = nsteps // nst
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.05); cpar = np.full(D, 10.0); gpar = np.full(D, 0.6)
    phi = np.repeat((0.5 * n / expo.sum())[:, None], K, 1)
    logLc = np.linspace(-LRC, LRC, QC); Lc = np.exp(logLc)
    logLs = np.linspace(-LRS, LRS, QS); Ls = np.exp(logLs)
    sc, ss = 0.4, 0.3
    pc, ps = 1.0 - np.exp(-DT / 600.0), 1.0 - np.exp(-DT / 300.0)
    postS = np.zeros((D, nsteps, QS)); postS[:, :, QS // 2] = 1.0
    ntrans = (nst - 1) * S
    ll_prev = -np.inf
    for it in range(iters):
        e = B.excite(c, kptr, pl, lag, A, cpar, gpar)
        ph = phi[c, binidx]
        lwc, lws = _log_prior(logLc, sc), _log_prior(logLs, ss)
        for _ in range(inner):
            ES = postS @ Ls
            postC, jc, frc, llc = common_update(c, step, ph, e, expo, phi, sbin, ES, postS, Lc, Ls, lwc, pc, nst, S)
            EC = postC @ Lc
            postS, js, frs, lls = specific_update(c, step, ph, e, expo, phi, sbin, EC, postC, Lc, Ls, lws, ps, nst, S, D)
        r, zeta = responsibilities(c, step, ph, e, postC, postS, Lc, Ls)
        ES = postS @ Ls; EC = postC @ Lc
        Mj = B.masses(c, ca, cb, cn, cpar, gpar)
        ll = llc + lls - (A * Mj[None, :]).sum()
        T, hist, lagsum = B.pair_stats(c, kptr, pl, lag, lagbin, A, cpar, gpar, zeta)
        # level M-steps (common and specific separately)
        # log-sds, kept inside [0.03, 1.5]: a factor with no variation in the data must not collapse
        # the prior to a point (0/0 in the log prior)
        sc = float(np.clip(np.sqrt(np.sum(frc * logLc ** 2) / max(np.sum(frc), 1e-9)), 0.03, 1.5))
        ss = float(np.clip(np.sqrt(np.sum(frs * logLs ** 2) / max(np.sum(frs), 1e-9)), 0.03, 1.5))
        pc = min(max(jc / ntrans, 1e-5), 0.5); ps = min(max(js / (D * ntrans), 1e-5), 0.5)
        # profile: phi_i = sum r / sum expo * E[C] * E[S_i]
        num = np.zeros((D, K)); np.add.at(num, (c, binidx), r)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, EC * ES[i] * expo)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        for j in range(D):
            Tj = T[:, j].sum()
            if Tj <= 1e-9:
                continue
            lagmean = np.where(hist[j] > 0, lagsum[j] / np.maximum(hist[j], 1e-300), 0.5 * (B.LAG_EDGES[:-1] + B.LAG_EDGES[1:]))
            res = minimize(B.kernel_obj, np.array([np.log(cpar[j]), np.log(gpar[j])]),
                           args=(hist[j], lagmean, Tj, j, c, ca, cb, cn), method="L-BFGS-B",
                           bounds=[(np.log(0.05), np.log(300.0)), (np.log(0.05), np.log(5.0))], options={"maxiter": 50})
            cpar[j], gpar[j] = np.exp(res.x)
        Mj = B.masses(c, ca, cb, cn, cpar, gpar)
        A = T / np.maximum(Mj[None, :], 1e-12)
        if it > 15 and abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    f = 1.0 - np.bincount(c, weights=r, minlength=D) / np.maximum(n, 1.0)
    return A, np.clip(f, 0.0, 1.0), dict(ll=ll, sc=sc, ss=ss, dwell_c=DT / pc, dwell_s=DT / ps, c=cpar, gamma=gpar, iters=it + 1)


def estimate(data_dir):
    P = B.prep(data_dir)
    A, f, _ = fit(P)
    A = np.where(A < 1e-4, 0.0, A)
    return {"branching_matrix": A.round(6).tolist(), "endogenous_fraction": f.round(6).tolist()}
