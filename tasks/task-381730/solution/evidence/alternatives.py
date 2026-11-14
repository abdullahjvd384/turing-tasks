"""The two correct alternatives of task 381730 (hawkes-branching-inference). They run LIVE in the real verifier
exactly like a submission (run_controls.py: alt_hmm_coarse, alt_lgcp_ar1); never graded by replay.

  hmm_coarse   the reference model (Markov-jump lognormal level integrated out by forward-backward) with
               different numerical choices: a 60-s instead of 30-s level grid, 41 instead of 61 level points,
               a 13-bin (30-minute) instead of 26-bin time-of-day profile and a different starting point
               (level log-sd 0.7, mean dwell 1500 s). Shares all of the reference's code.
  lgcp_ar1     a DIFFERENT level model: a stationary Gaussian AR(1) log-level on the 30-s grid (a discretised
               log-Gaussian Cox / Ornstein-Uhlenbeck background), integrated out by its own forward-backward
               with a general transition matrix; AR coefficient and stationary log-sd from moment M-steps. It
               shares the reference's data preparation, excitation sums, kernel M-step and pair statistics
               (ref_core: prep, excite, masses, pair_stats, kernel_obj), not its level model or E-step.

The estimator directory holds estimate.py (`import alternatives; alternatives.main("<variant>")`), this file and
ref_core.py (a byte copy of solution/estimate.py).
"""
import argparse
import json

import numpy as np
from numba import njit, prange
from scipy.optimize import minimize

import ref_core as O             # the reference (solution/estimate.py)

D = 3


def m_hmm_coarse(d):
    """Positive variant: the reference model with different numerical choices -- a 60-s instead
    of 30-s level grid in time, 41 instead of 61 level points, a 13-bin (30-minute) profile and
    a different starting point. Shows the verdict does not hinge on the discretisation."""
    old = (O.DT, O.Q, O.K)
    try:
        O.DT, O.Q, O.K = 60.0, 41, 13
        A, f, _ = O.fit(O.prep(d, dt=60.0), sigma0=0.7, dwell0=1500.0)
    finally:
        O.DT, O.Q, O.K = old
    return np.where(A < 1e-4, 0.0, A), f


@njit(cache=False, parallel=True)
def _ar1_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, x, Tm, pi0):
    """Forward-backward with a general transition matrix Tm on the log-level grid x (rows sum
    to 1) and initial weights pi0. Returns r, zeta, EL as the reference E-step, and the summed
    expected moments [E x_t^2, E x_t x_t+1, E x_t+1^2 over all transitions, E x_0^2 at the
    opens, log-likelihood without the excitation compensator]."""
    N = c.shape[0]; Qn = x.shape[0]; S = nsteps // nst
    Lq = np.exp(x)
    logem = np.zeros((D, nsteps, Qn))
    for n in range(N):
        i = c[n]; ph = phi[i, binidx[n]]
        for q in range(Qn):
            logem[i, step[n], q] += np.log(Lq[q] * ph + e[n])
    post = np.zeros((D, nsteps, Qn)); EL = np.zeros((D, nsteps))
    mom = np.zeros((D * S, 5))
    for ch in prange(D * S):
        i = ch // S; o = (ch % S) * nst
        em = np.zeros((nst, Qn)); al = np.zeros((nst, Qn)); be = np.zeros((nst, Qn))
        ll = 0.0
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
            al[0, q] = pi0[q] * em[0, q]; tot += al[0, q]
        for q in range(Qn):
            al[0, q] /= tot
        ll += np.log(tot)
        for t in range(1, nst):
            tot = 0.0
            for q2 in range(Qn):
                v = 0.0
                for q in range(Qn):
                    v += al[t - 1, q] * Tm[q, q2]
                al[t, q2] = v * em[t, q2]; tot += al[t, q2]
            for q in range(Qn):
                al[t, q] /= tot
            ll += np.log(tot)
        for q in range(Qn):
            be[nst - 1, q] = 1.0
        sxx = 0.0; sxy = 0.0; syy = 0.0
        w = np.zeros(Qn)
        for t in range(nst - 2, -1, -1):
            for q2 in range(Qn):
                w[q2] = em[t + 1, q2] * be[t + 1, q2]
            tot = 0.0; z = 0.0
            for q in range(Qn):
                v = 0.0
                for q2 in range(Qn):
                    v += Tm[q, q2] * w[q2]
                be[t, q] = v; tot += v
                z += al[t, q] * v
            for q in range(Qn):
                for q2 in range(Qn):
                    xi = al[t, q] * Tm[q, q2] * w[q2] / z
                    sxx += xi * x[q] * x[q]; sxy += xi * x[q] * x[q2]; syy += xi * x[q2] * x[q2]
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
        s0 = 0.0
        for q in range(Qn):
            s0 += post[i, o, q] * x[q] * x[q]
        mom[ch, 0] = sxx; mom[ch, 1] = sxy; mom[ch, 2] = syy; mom[ch, 3] = s0; mom[ch, 4] = ll
    zeta = np.zeros(N); r = np.zeros(N)
    for n in prange(N):
        i = c[n]; ph = phi[i, binidx[n]]; s = step[n]
        z = 0.0; eta = 0.0
        for q in range(Qn):
            den = Lq[q] * ph + e[n]
            z += post[i, s, q] / den; eta += post[i, s, q] * Lq[q] / den
        zeta[n] = z; r[n] = eta * ph
    return r, zeta, EL, mom.sum(axis=0)


def m_lgcp_ar1(d, iters=300, tol=0.05, Qn=41):
    """Positive variant with a DIFFERENT persistent level process: the log-level is a stationary
    Gaussian AR(1) on the 30-s grid (a discretised log-Gaussian Cox / Ornstein-Uhlenbeck
    background) instead of the Markov jump process that generated the data; the AR coefficient
    and the stationary log-sd come from moment M-steps on the expected transition moments.
    Shows that the verdict depends on modelling the persistence of the activity level, not on
    guessing its exact form."""
    P = O.prep(d)
    t, c, binidx, step, expo, sbin, nst, nsteps = (P[k] for k in ("t", "c", "binidx", "step", "expo", "sbin", "nst", "nsteps"))
    ca, cb, cn, kptr, pl, lag, lagbin = (P[k] for k in ("ca", "cb", "cn", "kptr", "pl", "lag", "lagbin"))
    Kb = O.K
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.05); cpar = np.full(D, 3.0); gpar = np.full(D, 0.6)
    phi = np.repeat((0.5 * n / expo.sum())[:, None], Kb, 1)
    x = np.linspace(-O.LOG_RANGE, O.LOG_RANGE, Qn)
    a, s = 0.95, 0.5
    ntr = D * (nsteps // nst) * (nst - 1); nses = D * (nsteps // nst)
    ll_prev = -np.inf
    for it in range(iters):
        sd_inn = s * np.sqrt(max(1.0 - a * a, 1e-6))
        Tm = np.exp(-0.5 * ((x[None, :] - a * x[:, None]) / sd_inn) ** 2)
        Tm /= Tm.sum(1, keepdims=True)
        pi0 = np.exp(-0.5 * (x / s) ** 2); pi0 /= pi0.sum()
        e = O.excite(c, kptr, pl, lag, A, cpar, gpar)
        r, zeta, EL, mom = _ar1_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, x, Tm, pi0)
        sxx, sxy, syy, s0, ll = mom
        Mj = O.masses(c, ca, cb, cn, cpar, gpar)
        ll -= (A * Mj[None, :]).sum()
        T, hist, lagsum = O.pair_stats(c, kptr, pl, lag, lagbin, A, cpar, gpar, zeta)
        a = float(np.clip(sxy / sxx, 0.0, 0.9995))
        inn_var = (syy - 2 * a * sxy + a * a * sxx) / ntr
        s = float(np.sqrt((inn_var / max(1 - a * a, 1e-6) * ntr + s0) / (ntr + nses)))
        num = np.zeros((D, Kb)); np.add.at(num, (c, binidx), r)
        den = np.zeros((D, Kb))
        for i in range(D):
            np.add.at(den[i], sbin, EL[i] * expo)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        for j in range(D):
            Tj = T[:, j].sum()
            if Tj <= 1e-9:
                continue
            lagmean = np.where(hist[j] > 0, lagsum[j] / np.maximum(hist[j], 1e-300), 0.5 * (O.LAG_EDGES[:-1] + O.LAG_EDGES[1:]))
            res = minimize(O.kernel_obj, np.array([np.log(cpar[j]), np.log(gpar[j])]),
                           args=(hist[j], lagmean, Tj, j, c, ca, cb, cn), method="L-BFGS-B",
                           bounds=[(np.log(0.05), np.log(300.0)), (np.log(0.05), np.log(5.0))], options={"maxiter": 50})
            cpar[j], gpar[j] = np.exp(res.x)
        Mj = O.masses(c, ca, cb, cn, cpar, gpar)
        A = T / np.maximum(Mj[None, :], 1e-12)
        if it > 20 and abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    f = 1.0 - np.bincount(c, weights=r, minlength=D) / np.maximum(n, 1.0)
    return np.where(A < 1e-4, 0.0, A), np.clip(f, 0.0, 1.0)


VARIANTS = {"hmm_coarse": m_hmm_coarse, "lgcp_ar1": m_lgcp_ar1}


def main(variant):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    A, f = VARIANTS[variant](args.data_dir)
    with open(args.output, "w") as fh:
        json.dump({"branching_matrix": np.round(A, 6).tolist(),
                   "endogenous_fraction": np.round(np.clip(f, 0.0, 1.0), 6).tolist()}, fh)
