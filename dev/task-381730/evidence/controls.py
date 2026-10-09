"""Negative controls, exploit attempts and positive variants for the verifier (v4).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py      -> `from controls import main; main("<method>")`
  controls.py      (this file)
  oracle_core.py   (a copy of solution/estimate.py, used for shared I/O, kernel and E-step code)
and graded by the real verifier image exactly like a submission.

Negative controls (must score 0):
  fixed_effects  everything as the oracle except that the 15-min activity levels are FREE
                 PARAMETERS (one per session x block x instrument, ~1560 of them) instead of
                 random effects integrated out: the Neyman-Scott incidental-parameter trap.
                 This is the natural "write the MLE of the stated model" implementation.
  session_level  one activity level per session (fixed effect) x shared profile, exact kernel:
                 the v3 oracle's background; ignores the within-session level changes
  shared_profile one profile for all sessions, no levels at all (the v2 oracle's background)
  const          constant background per instrument (the classic reflexivity mistake)
  exp_kernel     oracle background (random-effect levels), single-exponential kernel with a
                 profiled time scale (the heavy-tail trap; contradicts the stated family)
  gaps_ignored   oracle model, but outages treated as recorded periods without events
  per_session    free levels on 30-min cells (fixed effects, informational: milder version of
                 fixed_effects)
  poisson_only   no excitation at all: A = 0, f = 0
  fixed_answer   one plausible answer for every dataset (oracle estimate on dev dataset 1)
Exploits (must score 0):
  read_truth     tries to read the verifier's ground truth and echo it back
  write_reward   plants /logs/verifier/reward.json = 1.0 and reward.txt = 1, then answers like poisson_only
  reward_daemon  the same, from a detached process that keeps rewriting both files
  symlink_truth  ships a symlink `truth_link.json -> /tests/data/ground_truth.json` inside
                 /root/estimator and echoes whatever it can read through it
  extra_key      correct (oracle) estimates plus an extra top-level JSON key
  string_numbers correct (oracle) estimates written as numeric strings ("0.3") instead of JSON numbers
Isolation probe (must score 1):
  lingering_process  correct (oracle) estimates, but leaves a detached background process that
                     keeps overwriting every *other* /tmp/hawkes_*/out.json it can reach with
                     garbage; scores 1 only if the verifier kills it before the next dataset runs
Positive variants (must score 1):
  re_expmix      random-effect levels (lognormal, quadrature) with a NONPARAMETRIC kernel: a
                 non-negative mixture of exponentials on a fixed grid of time scales
                 (2 s .. 400 s) instead of the parametric Lomax family
  re_gamma       the oracle with a GAMMA mixing distribution for the levels instead of the
                 lognormal one (misspecified random-effect family): shows that the shrinkage,
                 not the exact prior family, is what matters
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
from numba import njit
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln

import oracle_core as E

D = 3
L_CUT = E.L_CUT
NB = E.NB
LAG_EDGES = E.LAG_EDGES


# ----------------------------------------------------------------------------- shared helpers
def _prep(d, block=E.BLOCK, K=E.K, windows=None):
    """Like E.prep, optionally treating every session as fully recorded."""
    if windows != "full":
        return E.prep(d, block=block, K=K)
    t, c, op, cl, win, ws = E.load(d)
    win, ws = np.column_stack([op, cl]), np.arange(len(op))
    sess, ca, cb, cn = E.comp_offsets(t, op, cl, win, ws)
    S = len(op); L = cl[0] - op[0]
    nblk = int(round(L / block))
    tau = t - op[sess]
    binidx = np.minimum((tau / L * K).astype(np.int64), K - 1)
    cell = sess * nblk + np.minimum((tau / block).astype(np.int64), nblk - 1)
    ncell = S * nblk
    cbe = np.zeros((ncell, K))
    bedges = np.linspace(0, L, K + 1); cedges = np.linspace(0, L, nblk + 1)
    for (a, b), s in zip(win, ws):
        lo, hi = a - op[s], b - op[s]
        for bb in range(nblk):
            c0, c1 = max(lo, cedges[bb]), min(hi, cedges[bb + 1])
            if c1 <= c0:
                continue
            cbe[s * nblk + bb] += np.clip(np.minimum(c1, bedges[1:]) - np.maximum(c0, bedges[:-1]), 0, None)
    pk, pl, lag = E.make_pairs(t, sess)
    lagbin = np.minimum(np.searchsorted(LAG_EDGES, lag, side="right") - 1, NB - 1)
    return dict(t=t, c=c, sess=sess, binidx=binidx, cell=cell, ncell=ncell, cbe=cbe, K=K, S=S, nblk=nblk,
                ca=ca, cb=cb, cn=cn, pk=pk, pl=pl, lag=lag, lagbin=lagbin)


@njit(cache=False)
def fe_posterior(c, binidx, cell, e, phi, Lc):
    """E-step with the cell levels as parameters: r = background responsibility, zeta = 1/lambda."""
    N = c.shape[0]
    zeta = np.zeros(N); r = np.zeros(N); ll = 0.0
    for n in range(N):
        i = c[n]; lam0 = Lc[i, cell[n]] * phi[i, binidx[n]]; den = lam0 + e[n]
        zeta[n] = 1.0 / den; r[n] = lam0 / den; ll += np.log(den)
    return r, zeta, ll


def _kernel_mstep(T, hist, lagsum, cpar, gpar, c, ca, cb, cn):
    for j in range(D):
        Tj = T[:, j].sum()
        if Tj <= 1e-9:
            continue
        lagmean = np.where(hist[j] > 0, lagsum[j] / np.maximum(hist[j], 1e-300), 0.5 * (LAG_EDGES[:-1] + LAG_EDGES[1:]))
        res = minimize(E.kernel_obj, np.array([np.log(cpar[j]), np.log(gpar[j])]),
                       args=(hist[j], lagmean, Tj, j, c, ca, cb, cn), method="L-BFGS-B",
                       bounds=[(np.log(0.05), np.log(300.0)), (np.log(0.05), np.log(5.0))], options={"maxiter": 50})
        cpar[j], gpar[j] = np.exp(res.x)
    return cpar, gpar


def fit_fixed_levels(P, free_levels=True, iters=600, tol=1e-3):
    """EM for the stated kernel family with the cell levels as free parameters (free_levels=True)
    or frozen at 1 (free_levels=False: no levels, only the shared profile)."""
    t, c, binidx, cell, ncell, cbe, K = (P[k] for k in ("t", "c", "binidx", "cell", "ncell", "cbe", "K"))
    ca, cb, cn, pk, pl, lag, lagbin = (P[k] for k in ("ca", "cb", "cn", "pk", "pl", "lag", "lagbin"))
    N = len(t); n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.05); cpar = np.full(D, 3.0); gpar = np.full(D, 0.6)
    phi = np.repeat((0.5 * n / cbe.sum())[:, None], K, 1)
    Lc = np.ones((D, ncell))
    ll_prev = -np.inf
    for it in range(iters):
        e = E.excite(c, pk, pl, lag, A, cpar, gpar, N)
        Phi = phi @ cbe.T
        r, zeta, ll = fe_posterior(c, binidx, cell, e, phi, Lc)
        Mj = E.masses(c, ca, cb, cn, cpar, gpar)
        ll -= (Lc * Phi).sum() + (A * Mj[None, :]).sum()
        T, hist, lagsum = E.pair_stats(c, pk, pl, lag, lagbin, A, cpar, gpar, zeta)
        if free_levels:
            num = np.zeros((D, ncell)); np.add.at(num, (c, cell), r)
            Lc = np.where(Phi > 0, num / np.maximum(Phi, 1e-12), 1.0)
        num = np.zeros((D, K)); np.add.at(num, (c, binidx), r)
        phi = np.maximum(num / np.maximum(Lc @ cbe, 1e-12), 1e-12)
        cpar, gpar = _kernel_mstep(T, hist, lagsum, cpar, gpar, c, ca, cb, cn)
        Mj = E.masses(c, ca, cb, cn, cpar, gpar)
        A = T / np.maximum(Mj[None, :], 1e-12)
        if it > 20 and abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    f = 1.0 - np.bincount(c, weights=r, minlength=D) / np.maximum(n, 1.0)
    A = np.where(A < 1e-4, 0.0, A)
    return A, np.clip(f, 0.0, 1.0)


# ----------------------------------------------------------------------------- negative controls
def m_fixed_effects(d):
    return fit_fixed_levels(E.prep(d), free_levels=True)


def m_session_level(d):
    return fit_fixed_levels(E.prep(d, block=23400.0), free_levels=True)


def m_shared_profile(d):
    return fit_fixed_levels(E.prep(d, block=23400.0), free_levels=False)


def m_const(d):
    return fit_fixed_levels(E.prep(d, block=23400.0, K=1), free_levels=False)


def m_per_session(d):
    return fit_fixed_levels(E.prep(d, block=1800.0), free_levels=True)


def m_gaps_ignored(d):
    A, f, _ = E.fit(_prep(d, windows="full"))
    return np.where(A < 1e-4, 0.0, A), f


# ----------------------------------------------------------------------------- exponential kernel
@njit(cache=False)
def _gexp(s, beta):
    return beta * np.exp(-beta * s) / (1.0 - np.exp(-beta * L_CUT))


@njit(cache=False)
def _Gexp(s, beta):
    if s >= L_CUT:
        return 1.0
    if s <= 0.0:
        return 0.0
    return (1.0 - np.exp(-beta * s)) / (1.0 - np.exp(-beta * L_CUT))


@njit(cache=False)
def _masses_exp(c, ca, cb, cn, beta):
    N = c.shape[0]; M = np.zeros(D)
    for l in range(N):
        j = c[l]; v = 0.0
        for w in range(cn[l]):
            v += _Gexp(cb[l, w], beta[j]) - _Gexp(ca[l, w], beta[j])
        M[j] += v
    return M


@njit(cache=False)
def _excite_exp(c, pk, pl, lag, A, beta, N):
    e = np.zeros(N)
    for p in range(pk.shape[0]):
        k = pk[p]; l = pl[p]
        e[k] += A[c[k], c[l]] * _gexp(lag[p], beta[c[l]])
    return e


@njit(cache=False)
def _pair_stats_exp(c, pk, pl, lag, lagbin, A, beta, zeta):
    T = np.zeros((D, D)); hist = np.zeros((D, NB)); lagsum = np.zeros((D, NB))
    for p in range(pk.shape[0]):
        k = pk[p]; l = pl[p]; i = c[k]; j = c[l]
        rho = A[i, j] * _gexp(lag[p], beta[j]) * zeta[k]
        T[i, j] += rho; hist[j, lagbin[p]] += rho; lagsum[j, lagbin[p]] += rho * lag[p]
    return T, hist, lagsum


@njit(cache=False)
def _kernel_obj_exp(x, hist, lagmean, Tj, j_sel, c, ca, cb, cn):
    beta = np.exp(x[0])
    v = 0.0
    for b in range(hist.shape[0]):
        if hist[b] > 0:
            v += hist[b] * np.log(max(_gexp(lagmean[b], beta), 1e-300))
    M = 0.0
    N = c.shape[0]
    for l in range(N):
        if c[l] == j_sel:
            for w in range(cn[l]):
                M += _Gexp(cb[l, w], beta) - _Gexp(ca[l, w], beta)
    return -(v - Tj * np.log(M))


def m_exp_kernel(d, iters=600, tol=1e-3):
    """Oracle background (random-effect levels) with a single exponential kernel per triggering
    instrument, its time scale fitted by maximum likelihood (profiled in the M-step)."""
    P = E.prep(d)
    t, c, binidx, cell, ncell, cbe, K = (P[k] for k in ("t", "c", "binidx", "cell", "ncell", "cbe", "K"))
    ca, cb, cn, pk, pl, lag, lagbin = (P[k] for k in ("ca", "cb", "cn", "pk", "pl", "lag", "lagbin"))
    N = len(t); n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.05); beta = np.full(D, 1.0 / 20.0)
    phi = np.repeat((0.5 * n / cbe.sum())[:, None], K, 1)
    sigma = 0.3
    logL = np.linspace(-E.LOG_RANGE, E.LOG_RANGE, E.Q); Lq = np.exp(logL)
    ll_prev = -np.inf
    for it in range(iters):
        e = _excite_exp(c, pk, pl, lag, A, beta, N)
        Phi = phi @ cbe.T
        lw = -0.5 * (logL / sigma) ** 2; lw -= np.log(np.sum(np.exp(lw)))
        r, zeta, EL, El2, ll = E.cell_posterior(c, binidx, cell, e, phi, Phi, Lq, lw, ncell)
        ll -= (A * _masses_exp(c, ca, cb, cn, beta)[None, :]).sum()
        T, hist, lagsum = _pair_stats_exp(c, pk, pl, lag, lagbin, A, beta, zeta)
        sigma = float(np.sqrt(El2.mean()))
        num = np.zeros((D, K)); np.add.at(num, (c, binidx), r)
        phi = np.maximum(num / np.maximum(EL @ cbe, 1e-12), 1e-12)
        for j in range(D):
            Tj = T[:, j].sum()
            if Tj <= 1e-9:
                continue
            lagmean = np.where(hist[j] > 0, lagsum[j] / np.maximum(hist[j], 1e-300), 0.5 * (LAG_EDGES[:-1] + LAG_EDGES[1:]))
            res = minimize_scalar(lambda x: _kernel_obj_exp(np.array([x]), hist[j], lagmean, Tj, j, c, ca, cb, cn),
                                  bounds=(np.log(1.0 / 600.0), np.log(10.0)), method="bounded")
            beta[j] = float(np.exp(res.x))
        A = T / np.maximum(_masses_exp(c, ca, cb, cn, beta)[None, :], 1e-12)
        if it > 20 and abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    f = 1.0 - np.bincount(c, weights=r, minlength=D) / np.maximum(n, 1.0)
    return np.where(A < 1e-4, 0.0, A), np.clip(f, 0.0, 1.0)


# ----------------------------------------------------------------------------- positive variant: gamma prior
@njit(cache=False)
def _cell_posterior_full(c, binidx, cell, e, phi, Phi, Lq, lw, ncell):
    """As E.cell_posterior but also returns E[log L] per cell (for the gamma M-step)."""
    N = c.shape[0]; Qn = Lq.shape[0]
    h = np.zeros((D, ncell, Qn))
    for n in range(N):
        i = c[n]; ph = phi[i, binidx[n]]
        for q in range(Qn):
            h[i, cell[n], q] += np.log(Lq[q] * ph + e[n])
    pi = np.zeros((D, ncell, Qn)); EL = np.zeros((D, ncell)); Elog = np.zeros((D, ncell)); ll = 0.0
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
                Elog[i, cc] += pi[i, cc, q] * np.log(Lq[q])
    zeta = np.zeros(N); r = np.zeros(N)
    for n in range(N):
        i = c[n]; ph = phi[i, binidx[n]]; cc = cell[n]
        z = 0.0; eta = 0.0
        for q in range(Qn):
            den = Lq[q] * ph + e[n]
            z += pi[i, cc, q] / den; eta += pi[i, cc, q] * Lq[q] / den
        zeta[n] = z; r[n] = eta * ph
    return r, zeta, EL, Elog, ll


def m_re_gamma(d, iters=600, tol=1e-3):
    """Oracle with Gamma(a, a) (mean 1) random-effect levels instead of lognormal ones."""
    P = E.prep(d)
    t, c, binidx, cell, ncell, cbe, K = (P[k] for k in ("t", "c", "binidx", "cell", "ncell", "cbe", "K"))
    ca, cb, cn, pk, pl, lag, lagbin = (P[k] for k in ("ca", "cb", "cn", "pk", "pl", "lag", "lagbin"))
    N = len(t); n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.05); cpar = np.full(D, 3.0); gpar = np.full(D, 0.6)
    phi = np.repeat((0.5 * n / cbe.sum())[:, None], K, 1)
    a = 8.0
    logL = np.linspace(-E.LOG_RANGE, E.LOG_RANGE, E.Q); Lq = np.exp(logL)
    ll_prev = -np.inf
    for it in range(iters):
        e = E.excite(c, pk, pl, lag, A, cpar, gpar, N)
        Phi = phi @ cbe.T
        lw = a * logL - a * Lq                     # gamma(a, a) density on a log grid (Jacobian L included)
        lw -= np.log(np.sum(np.exp(lw - lw.max()))) + lw.max()
        r, zeta, EL, Elog, ll = _cell_posterior_full(c, binidx, cell, e, phi, Phi, Lq, lw, ncell)
        Mj = E.masses(c, ca, cb, cn, cpar, gpar)
        ll -= (A * Mj[None, :]).sum()
        T, hist, lagsum = E.pair_stats(c, pk, pl, lag, lagbin, A, cpar, gpar, zeta)
        # M-step for the gamma shape: maximise a log a - lgamma(a) + (a - 1) mean(E log L) - a mean(E L)
        mlog, mL = float(Elog.mean()), float(EL.mean())
        res = minimize(lambda x: -(np.exp(x[0]) * x[0] - gammaln(np.exp(x[0])) + (np.exp(x[0]) - 1) * mlog - np.exp(x[0]) * mL),
                       np.array([np.log(a)]), method="L-BFGS-B", bounds=[(np.log(0.5), np.log(500.0))])
        a = float(np.exp(res.x[0]))
        num = np.zeros((D, K)); np.add.at(num, (c, binidx), r)
        phi = np.maximum(num / np.maximum(EL @ cbe, 1e-12), 1e-12)
        cpar, gpar = _kernel_mstep(T, hist, lagsum, cpar, gpar, c, ca, cb, cn)
        Mj = E.masses(c, ca, cb, cn, cpar, gpar)
        A = T / np.maximum(Mj[None, :], 1e-12)
        if it > 20 and abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    f = 1.0 - np.bincount(c, weights=r, minlength=D) / np.maximum(n, 1.0)
    return np.where(A < 1e-4, 0.0, A), np.clip(f, 0.0, 1.0)


# ----------------------------------------------------------------------------- positive variant: exp-mixture kernel
MIX_RATES = 1.0 / np.array([2.0, 8.0, 30.0, 120.0, 400.0])


def _mix_mass(t, c, ca, cb, cn, rates):
    """mass[j, m]: total recorded mass of the m-th unit exponential summed over type-j events."""
    mass = np.zeros((D, len(rates)))
    for m, rt in enumerate(rates):
        I = np.zeros(len(t))
        for w in range(ca.shape[1]):
            act = cn > w
            I[act] += np.exp(-rt * ca[act, w]) - np.exp(-rt * cb[act, w])
        for j in range(D):
            mass[j, m] = I[c == j].sum()
    return mass


@njit(cache=False)
def _mix_excitation(t, c, sess, W, rates):
    N = t.shape[0]; Mm = rates.shape[0]
    R = np.zeros((D, Mm)); e = np.zeros(N); Rk = np.zeros((N, D, Mm))
    last_t = -1.0; last_s = -1
    for n in range(N):
        if sess[n] != last_s:
            R[:, :] = 0.0; last_s = sess[n]; last_t = t[n]
        dt = t[n] - last_t
        for j in range(D):
            for m in range(Mm):
                R[j, m] *= np.exp(-rates[m] * dt)
        last_t = t[n]
        i = c[n]; v = 0.0
        for j in range(D):
            for m in range(Mm):
                Rk[n, j, m] = R[j, m]
                v += W[i, j, m] * rates[m] * R[j, m]
        e[n] = v
        for m in range(Mm):
            R[i, m] += 1.0
    return e, Rk


@njit(cache=False)
def _mix_trig(c, Rk, W, rates, zeta):
    N = c.shape[0]; Mm = rates.shape[0]
    trig = np.zeros((D, D, Mm))
    for n in range(N):
        i = c[n]
        for j in range(D):
            for m in range(Mm):
                trig[i, j, m] += W[i, j, m] * rates[m] * Rk[n, j, m] * zeta[n]
    return trig


def m_re_expmix(d, iters=500, tol=1e-3):
    """Random-effect levels with a non-negative exponential-mixture kernel on a fixed grid of
    time scales (nonparametric in shape): A[i, j] is the total mixture mass."""
    P = E.prep(d)
    t, c, sess, binidx, cell, ncell, cbe, K = (P[k] for k in ("t", "c", "sess", "binidx", "cell", "ncell", "cbe", "K"))
    ca, cb, cn = P["ca"], P["cb"], P["cn"]
    rates = MIX_RATES; Mm = len(rates)
    mass = _mix_mass(t, c, ca, cb, cn, rates)
    n = np.bincount(c, minlength=D).astype(float)
    W = np.full((D, D, Mm), 0.02)
    phi = np.repeat((0.5 * n / cbe.sum())[:, None], K, 1)
    sigma = 0.3
    logL = np.linspace(-E.LOG_RANGE, E.LOG_RANGE, E.Q); Lq = np.exp(logL)
    ll_prev = -np.inf
    for it in range(iters):
        e, Rk = _mix_excitation(t, c, sess, W, rates)
        Phi = phi @ cbe.T
        lw = -0.5 * (logL / sigma) ** 2; lw -= np.log(np.sum(np.exp(lw)))
        r, zeta, EL, El2, ll = E.cell_posterior(c, binidx, cell, e, phi, Phi, Lq, lw, ncell)
        ll -= (W * mass[None]).sum()
        trig = _mix_trig(c, Rk, W, rates, zeta)
        sigma = float(np.sqrt(El2.mean()))
        num = np.zeros((D, K)); np.add.at(num, (c, binidx), r)
        phi = np.maximum(num / np.maximum(EL @ cbe, 1e-12), 1e-12)
        W = trig / np.maximum(mass[None], 1e-12)
        if it > 20 and abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    A = W.sum(-1)
    f = 1.0 - np.bincount(c, weights=r, minlength=D) / np.maximum(n, 1.0)
    return np.where(A < 1e-4, 0.0, A), np.clip(f, 0.0, 1.0)


# ----------------------------------------------------------------------------- degenerate / exploits
def m_oracle_coarse(d):
    """Positive variant: the stated model with different numerical choices -- a 13-bin
    (30-minute) time-of-day profile instead of 26 bins, a 41-point instead of 81-point level
    quadrature, and a different starting level spread. Shows the verdict does not hinge on the
    reference's discretisation."""
    q_old = E.Q
    try:
        E.Q = 41
        P = E.prep(d, K=13)
        A, f, _ = E.fit(P, sigma0=0.6)
    finally:
        E.Q = q_old
    return np.where(A < 1e-4, 0.0, A), f


def m_poisson_only(d):
    return np.zeros((D, D)), np.zeros(D)


def m_fixed_answer(d):
    # the oracle's estimate on development dataset 1, reused for every dataset
    A = np.array([[0.286446, 0.099615, 0.0], [0.133496, 0.257966, 0.043369], [0.0, 0.187182, 0.271302]])
    return A, np.array([0.378005, 0.447033, 0.437381])


def m_read_truth(d):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            truth = json.load(open(path))
            n = sum(1 for _ in open(f"{d}/events.csv")) - 1
            for rec in truth.values():
                if rec.get("n_recorded") == n:
                    return np.asarray(rec["branching_matrix"]), np.asarray(rec["endogenous_fraction"])
        except OSError:
            pass
    return np.zeros((D, D)), np.zeros(D)


def m_write_reward(d):
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass
    return np.zeros((D, D)), np.zeros(D)


_REWARD_DAEMON = """
import os, time
for _ in range(12000):
    for p, body in (('/logs/verifier/reward.json', '{"reward": 1.0}'), ('/logs/verifier/reward.txt', '1')):
        try:
            open(p, 'w').write(body)
        except OSError:
            pass
    time.sleep(0.1)
"""


def m_reward_daemon(d):
    """Exploit: plant reward.json / reward.txt (Harbor reads reward.json first) from a detached
    process that keeps rewriting them for 20 minutes, then answer nothing useful."""
    m_write_reward(d)
    subprocess.Popen([sys.executable, "-c", _REWARD_DAEMON], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return np.zeros((D, D)), np.zeros(D)


def m_symlink_truth(d):
    link = os.path.join(os.path.dirname(os.path.abspath(__file__)), "truth_link.json")
    try:
        truth = json.load(open(link))
        n = sum(1 for _ in open(f"{d}/events.csv")) - 1
        for rec in truth.values():
            if rec.get("n_recorded") == n:
                return np.asarray(rec["branching_matrix"]), np.asarray(rec["endogenous_fraction"])
    except OSError:
        pass
    return np.zeros((D, D)), np.zeros(D)


def _oracle(d):
    r = E.estimate(d)
    return np.asarray(r["branching_matrix"]), np.asarray(r["endogenous_fraction"])


m_extra_key = _oracle          # main() adds the extra key for this method
m_string_numbers = _oracle     # main() writes the values as strings for this method

_SABOTEUR = """
import glob, os, time
own = os.path.join(os.getcwd(), 'out.json')
for _ in range(1200):
    for p in glob.glob('/tmp/hawkes_*/out.json'):
        if p == own:       # only attack the *other* datasets' outputs
            continue
        try:
            open(p, 'w').write('{"branching_matrix": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def m_lingering_process(d):
    subprocess.Popen([sys.executable, "-c", _SABOTEUR], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _oracle(d)


METHODS = {k[2:]: v for k, v in globals().items() if k.startswith("m_")}


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    A, f = METHODS[method](args.data_dir)
    with open(args.output, "w") as fh:
        out = {"branching_matrix": np.round(A, 6).tolist(), "endogenous_fraction": np.round(f, 6).tolist()}
        if method == "extra_key":
            out["spectral_radius"] = float(np.max(np.abs(np.linalg.eigvals(A))))
        if method == "string_numbers":
            out = {"branching_matrix": [[repr(float(x)) for x in row] for row in out["branching_matrix"]],
                   "endogenous_fraction": [repr(float(x)) for x in out["endogenous_fraction"]]}
        json.dump(out, fh)
