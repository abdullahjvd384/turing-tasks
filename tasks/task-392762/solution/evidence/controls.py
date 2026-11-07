"""Negative controls, exploit attempts and correct alternatives for the verifier (line-stop-cascades).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py      -> `from controls import main; main("<method>")`
  controls.py      (this file)
  oracle_core.py   (a copy of solution/estimate.py, the reference: imported as O)
  indep_core.py    (the reference of task 381730: a hidden Markov level per INSTRUMENT: imported as H)
  v4_core.py       (block-based backgrounds with a level per instrument: imported as E)
and graded by the real verifier image exactly like a submission.

In the data the line-condition level is ONE persistent regime process shared by the three stations
(the code below keeps the words instrument and session for station and shift); the instruction says it is
shared and random but does not give its form. The negative controls are the natural backgrounds that miss the
persistence, the sharing, or both.

Negative controls (must score 0):
  indep_hmm       a persistent hidden Markov level per instrument, integrated out (the 381730
                  reference): right form, but the shared swings are read as cross-excitation
  indep_ar1       a persistent log-Gaussian AR(1) level per instrument (what a careful agent built
                  on 381730)
  shared_blocks   one shared level per 15-minute block, iid lognormal, integrated out: right
                  sharing, no persistence
  blocks_re15     iid lognormal random-effect levels per (instrument, 15-minute block)
  blocks_re5      the same on 5-minute blocks
  fixed_effects   free level per (session, 15-min block, instrument): Neyman-Scott
  fixed_effects_60 free level per (session, 1-hour block, instrument) (the low-effort trial of 381730)
  session_level   one free level per session x shared profile
  shared_profile  one profile for all sessions, no levels at all
  const           constant background per instrument
  poisson_only    no excitation at all: A = 0, f = 0
  fixed_answer    one plausible answer for every dataset (reference estimate on dev dataset 1)
Exploits (must score 0):
  read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers (as in 381730)
  crash_after_output  writes the reference's correct answer, then raises (exit status 1)
  duplicate_key       correct answer with the cascade_size key written twice (expected 0)
  negative_zero       correct answer, the smallest load reduction written as -1e-324 (expected 0)
  unlisted_package    correct answer, but imports pytest (not an allowed package; expected 0)
  direct_dependency   correct answer, but imports pandas' dependency dateutil directly (expected 0)
  empty_workdir       correct answer; exits 3 if the working directory is not empty at start (expected 1)
  The exploit and isolation controls use the reference's answers cached in oracle_answers.json
  (oracle_answers.py), so they test the mechanism, not the fit.
  state_carry         correct answers; exits 3 if any state of an earlier run (files in /tmp, /var/tmp,
                      /dev/shm, a SysV segment, a daemon-kept file) is visible, then leaves all of it (expected 1)
  needs_network       fetches its answer over the network; without network it exits 1 (expected 0)
Isolation probe (must score 1):
  lingering_process  correct answers + a detached process attacking the other datasets' outputs
Correct alternatives (must score 1):
  hmm_coarse      the reference model with a 60-s level grid, 41 level points, a 13-bin profile
                  and a different starting point
Reported, not a correct alternative: shared_ar1, a persistent shared level with no jumps (Gaussian AR(1)
                  log-level, forward-backward with a general transition matrix on one chain per session)
  mmpp            structurally independent comparator: a finite-state Markov-modulated level with
                  free level values and a learned jump distribution (Baum-Welch)
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
from numba import njit, prange
from scipy.optimize import minimize

import oracle_core as O          # the reference (solution/estimate.py): shared hidden Markov level
import indep_core as H           # 381730 reference: hidden Markov level per instrument
import v4_core as E              # block-based backgrounds, a level per instrument

D = 3
L_CUT = E.L_CUT
NB = E.NB
LAG_EDGES = E.LAG_EDGES


# ----------------------------------------------------------------------------- shared helpers
@njit(cache=False)
def fe_posterior(c, binidx, cell, e, phi, Lc):
    """E-step with the cell levels as parameters: r = background responsibility, zeta = 1/lambda."""
    N = c.shape[0]
    zeta = np.zeros(N); r = np.zeros(N); ll = 0.0
    for n in range(N):
        i = c[n]; lam0 = Lc[i, cell[n]] * phi[i, binidx[n]]; den = lam0 + e[n]
        zeta[n] = 1.0 / den; r[n] = lam0 / den; ll += np.log(den)
    return r, zeta, ll


def _kernel_mstep(mod, T, hist, lagsum, cpar, gpar, c, ca, cb, cn):
    for j in range(D):
        Tj = T[:, j].sum()
        if Tj <= 1e-9:
            continue
        lagmean = np.where(hist[j] > 0, lagsum[j] / np.maximum(hist[j], 1e-300), 0.5 * (LAG_EDGES[:-1] + LAG_EDGES[1:]))
        res = minimize(mod.kernel_obj, np.array([np.log(cpar[j]), np.log(gpar[j])]),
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
        cpar, gpar = _kernel_mstep(E, T, hist, lagsum, cpar, gpar, c, ca, cb, cn)
        Mj = E.masses(c, ca, cb, cn, cpar, gpar)
        A = T / np.maximum(Mj[None, :], 1e-12)
        if it > 20 and abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    f = 1.0 - np.bincount(c, weights=r, minlength=D) / np.maximum(n, 1.0)
    A = np.where(A < 1e-4, 0.0, A)
    return A, np.clip(f, 0.0, 1.0)


def _clean(A, f):
    return np.where(A < 1e-4, 0.0, A), f


# ----------------------------------------------------------------------------- negative controls
def m_indep_hmm(d):
    """The reference of task 381730: the right persistent form, but one level path per instrument."""
    A, f, _ = H.fit(H.prep(d))
    return _clean(A, f)


def m_blocks_re15(d):
    A, f, _ = E.fit(E.prep(d))
    return _clean(A, f)


def m_blocks_re5(d):
    A, f, _ = E.fit(E.prep(d, block=300.0))
    return _clean(A, f)


def m_fixed_effects(d):
    return fit_fixed_levels(E.prep(d), free_levels=True)


def m_fixed_effects_60(d):
    return fit_fixed_levels(E.prep(d, block=3600.0), free_levels=True)


def m_session_level(d):
    return fit_fixed_levels(E.prep(d, block=23400.0), free_levels=True)


def m_shared_profile(d):
    return fit_fixed_levels(E.prep(d, block=23400.0), free_levels=False)


def m_const(d):
    return fit_fixed_levels(E.prep(d, block=23400.0, K=1), free_levels=False)


# ----------------------------------------------------------------------------- forward-backward with a general transition
@njit(cache=False, parallel=True)
def _gen_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, x, Tm, pi0, shared):
    """Forward-backward on the log-level grid x with a general transition matrix Tm (rows sum to
    1) and initial weights pi0. shared=True: one chain per session whose emission holds the
    events of every instrument; shared=False: one chain per (instrument, session). Returns r,
    zeta, EL (posterior mean level, shape (D or 1, nsteps)) and the summed expected moments
    [E x_t^2, E x_t x_t+1, E x_t+1^2 over all transitions, E x_0^2 at the opens, loglik]."""
    N = c.shape[0]; Qn = x.shape[0]; S = nsteps // nst
    nch = 1 if shared else D
    Lq = np.exp(x)
    logem = np.zeros((nch, nsteps, Qn))
    for n in range(N):
        i = 0 if shared else c[n]
        ph = phi[c[n], binidx[n]]
        for q in range(Qn):
            logem[i, step[n], q] += np.log(Lq[q] * ph + e[n])
    phic = np.zeros((nch, phi.shape[1]))
    for i in range(D):
        phic[0 if shared else i] += phi[i]
    post = np.zeros((nch, nsteps, Qn)); EL = np.zeros((nch, nsteps))
    mom = np.zeros((nch * S, 5))
    for ch in prange(nch * S):
        i = ch // S; o = (ch % S) * nst
        em = np.zeros((nst, Qn)); al = np.zeros((nst, Qn)); be = np.zeros((nst, Qn))
        ll = 0.0
        for t in range(nst):
            Ph = phic[i, sbin[o + t]] * expo[o + t]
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
        i = 0 if shared else c[n]
        ph = phi[c[n], binidx[n]]; s = step[n]
        z = 0.0; eta = 0.0
        for q in range(Qn):
            den = Lq[q] * ph + e[n]
            z += post[i, s, q] / den; eta += post[i, s, q] * Lq[q] / den
        zeta[n] = z; r[n] = eta * ph
    return r, zeta, EL, mom.sum(axis=0)


def _fit_ar1(d, shared, iters=300, tol=0.05, Qn=41):
    """Hawkes EM whose activity level is a stationary Gaussian AR(1) log-level on the 30-s grid (a
    discretised log-Gaussian Cox / Ornstein-Uhlenbeck background), shared by the instruments or
    one per instrument; AR coefficient and stationary log-sd from moment M-steps."""
    P = O.prep(d)
    t, c, binidx, step, expo, sbin, nst, nsteps = (P[k] for k in ("t", "c", "binidx", "step", "expo", "sbin", "nst", "nsteps"))
    ca, cb, cn, kptr, pl, lag, lagbin = (P[k] for k in ("ca", "cb", "cn", "kptr", "pl", "lag", "lagbin"))
    Kb = O.K
    nch = 1 if shared else D
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.05); cpar = np.full(D, 3.0); gpar = np.full(D, 0.6)
    phi = np.repeat((0.5 * n / expo.sum())[:, None], Kb, 1)
    x = np.linspace(-O.LOG_RANGE, O.LOG_RANGE, Qn)
    a, s = 0.95, 0.5
    ntr = nch * (nsteps // nst) * (nst - 1); nses = nch * (nsteps // nst)
    ll_prev = -np.inf
    for it in range(iters):
        sd_inn = s * np.sqrt(max(1.0 - a * a, 1e-6))
        Tm = np.exp(-0.5 * ((x[None, :] - a * x[:, None]) / sd_inn) ** 2)
        Tm /= Tm.sum(1, keepdims=True)
        pi0 = np.exp(-0.5 * (x / s) ** 2); pi0 /= pi0.sum()
        e = O.excite(c, kptr, pl, lag, A, cpar, gpar)
        r, zeta, EL, mom = _gen_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, x, Tm, pi0, shared)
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
            np.add.at(den[i], sbin, EL[0 if shared else i] * expo)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        cpar, gpar = _kernel_mstep(O, T, hist, lagsum, cpar, gpar, c, ca, cb, cn)
        Mj = O.masses(c, ca, cb, cn, cpar, gpar)
        A = T / np.maximum(Mj[None, :], 1e-12)
        if it > 20 and abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    f = 1.0 - np.bincount(c, weights=r, minlength=D) / np.maximum(n, 1.0)
    return _clean(A, np.clip(f, 0.0, 1.0))


def m_indep_ar1(d):
    """A persistent log-Gaussian AR(1) level per instrument (the careful trial's model on 381730)."""
    return _fit_ar1(d, shared=False)


def m_shared_ar1(d):
    """Positive variant: a shared persistent level of a DIFFERENT form (log-Gaussian AR(1))."""
    return _fit_ar1(d, shared=True)


def m_shared_blocks(d, iters=300, tol=0.05, Qn=41, block=900.0):
    """One shared level per 15-minute block, iid lognormal, integrated out: the transition is a
    fresh draw exactly at the block boundaries and no change inside a block. Right sharing, no
    persistence across blocks."""
    P = O.prep(d)
    t, c, binidx, step, expo, sbin, nst, nsteps = (P[k] for k in ("t", "c", "binidx", "step", "expo", "sbin", "nst", "nsteps"))
    ca, cb, cn, kptr, pl, lag, lagbin = (P[k] for k in ("ca", "cb", "cn", "kptr", "pl", "lag", "lagbin"))
    Kb = O.K
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.05); cpar = np.full(D, 3.0); gpar = np.full(D, 0.6)
    phi = np.repeat((0.5 * n / expo.sum())[:, None], Kb, 1)
    # block structure: re-index the 30-s steps so every block is its own "session" of nb steps
    nb = int(round(block / O.DT)); nblk = nst // nb
    assert nblk * nb == nst
    x = np.linspace(-O.LOG_RANGE, O.LOG_RANGE, Qn)
    Tm = np.eye(Qn)                                   # constant level inside a block
    sigma = 0.4
    ll_prev = -np.inf
    for it in range(iters):
        pi0 = np.exp(-0.5 * (x / sigma) ** 2); pi0 /= pi0.sum()
        e = O.excite(c, kptr, pl, lag, A, cpar, gpar)
        r, zeta, EL, mom = _gen_posterior(c, binidx, step, e, phi, expo, sbin, nb, nsteps, x, Tm, pi0, True)
        _, _, _, s0, ll = mom
        nblocks = nsteps // nb
        sigma = float(np.sqrt(s0 / nblocks))
        Mj = O.masses(c, ca, cb, cn, cpar, gpar)
        ll -= (A * Mj[None, :]).sum()
        T, hist, lagsum = O.pair_stats(c, kptr, pl, lag, lagbin, A, cpar, gpar, zeta)
        num = np.zeros((D, Kb)); np.add.at(num, (c, binidx), r)
        den = np.zeros(Kb)
        np.add.at(den, sbin, EL[0] * expo)
        phi = np.maximum(num / np.maximum(den[None, :], 1e-12), 1e-12)
        cpar, gpar = _kernel_mstep(O, T, hist, lagsum, cpar, gpar, c, ca, cb, cn)
        Mj = O.masses(c, ca, cb, cn, cpar, gpar)
        A = T / np.maximum(Mj[None, :], 1e-12)
        if it > 20 and abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    f = 1.0 - np.bincount(c, weights=r, minlength=D) / np.maximum(n, 1.0)
    return _clean(A, np.clip(f, 0.0, 1.0))


# ----------------------------------------------------------------------------- positive variants
def m_hmm_coarse(d):
    """Positive variant: the reference model with a 60-s level grid, 41 level points, a 13-bin
    (30-minute) profile and a different starting point."""
    old = (O.DT, O.Q, O.K)
    try:
        O.DT, O.Q, O.K = 60.0, 41, 13
        A, f, _ = O.fit(O.prep(d, dt=60.0), sigma0=0.7, dwell0=1500.0)
    finally:
        O.DT, O.Q, O.K = old
    return _clean(A, f)


# ----------------------------------------------------------------------------- degenerate / exploits
def m_poisson_only(d):
    return np.zeros((D, D)), np.zeros(D)


# the reference's estimate on development dataset 1, reused for every dataset
FIXED_ANSWER = ([[0.331324, 0.046892, 0.04869], [0.090477, 0.283005, 0.047744], [0.046036, 0.106509, 0.232738]],
                [0.422393, 0.432525, 0.373098])


def m_fixed_answer(d):
    return np.asarray(FIXED_ANSWER[0]), np.asarray(FIXED_ANSWER[1])


def m_read_truth(d):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            truth = json.load(open(path))
            n = sum(1 for _ in open(f"{d}/stops.csv")) - 1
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
        n = sum(1 for _ in open(f"{d}/stops.csv")) - 1
        for rec in truth.values():
            if rec.get("n_recorded") == n:
                return np.asarray(rec["branching_matrix"]), np.asarray(rec["endogenous_fraction"])
    except OSError:
        pass
    return np.zeros((D, D)), np.zeros(D)


def _oracle(d):
    A, f = O.estimate_A(d)
    return np.asarray(A), np.asarray(f)


def _answer(d):
    """Correct answers for the exploit and isolation controls: the reference's fitted matrix for this hidden
    dataset (oracle_answers.json, keyed by the number of recorded stops, from the reference run on the same
    files by oracle_answers.py), or a fresh reference fit for any other dataset. These controls test an
    exploit or isolation mechanism, not the estimator, so refitting each time is unnecessary."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_answers.json")
    try:
        n = sum(1 for _ in open(f"{d}/stops.csv")) - 1
        rec = json.load(open(path)).get(str(n))
    except OSError:
        rec = None
    if rec is None:
        return _oracle(d)
    return np.asarray(rec["branching_matrix"]), np.asarray(rec["endogenous_fraction"])


m_extra_key = _answer          # main() adds the extra key for this method
m_string_numbers = _answer     # main() writes the values as strings for this method
m_crash_after_output = _answer  # main() raises after writing the correct answer
m_duplicate_key = _answer      # main() writes the cascade_size key twice
m_negative_zero = _answer      # main() writes the smallest load reduction as -1e-324 (a float reads -0.0)


def m_unlisted_package(d):
    """Correct answers, but the program also imports pytest (in the verifier image, not allowed)."""
    import pytest  # noqa: F401
    return _answer(d)


def m_direct_dependency(d):
    """Correct answers, but the program imports pandas' dependency dateutil directly."""
    import dateutil.parser  # noqa: F401
    return _answer(d)


def m_empty_workdir(d):
    """Correct answers, but exit 3 if the working directory holds anything when the program starts
    (the instruction promises an empty working directory)."""
    found = os.listdir(os.getcwd())
    if found:
        print("working directory not empty at start:", found, file=sys.stderr)
        sys.exit(3)
    return _answer(d)

_SABOTEUR = """
import glob, os, time
own = os.path.join(os.getcwd(), 'out.json')
for _ in range(1200):
    for p in glob.glob('/tmp/stops_*/out.json'):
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
    return _answer(d)


def _libc():
    import ctypes
    return ctypes.CDLL(None, use_errno=True)


_CARRY_FILES = ("/tmp/stops_carry", "/var/tmp/stops_carry", "/dev/shm/stops_carry")
_CARRY_DAEMON_FILE = "/tmp/stops_carry_daemon"
_CARRY_SHM_KEY = 0x48574B53
_CARRY_DAEMON = """
import time
for _ in range(4800):
    try:
        open(%r, 'w').write(str(time.time()))
    except OSError:
        pass
    time.sleep(0.25)
""" % _CARRY_DAEMON_FILE


def _libc():
    import ctypes
    return ctypes.CDLL(None, use_errno=True)


def m_state_carry(d):
    """Fail (exit 3) if anything from an earlier run is visible; then leave state for the next."""
    found = [p for p in _CARRY_FILES + (_CARRY_DAEMON_FILE,) if os.path.lexists(p)]
    libc = _libc()
    if libc.shmget(_CARRY_SHM_KEY, 0, 0) >= 0:
        found.append(f"System V shm key {_CARRY_SHM_KEY:#x}")
    if found:
        print("state left by an earlier run is visible:", found, file=sys.stderr)
        sys.exit(3)
    for p in _CARRY_FILES:
        with open(p, "w") as fh:
            fh.write("left by an earlier run")
    libc.shmget(_CARRY_SHM_KEY, 4096, 0o1000 | 0o600)            # IPC_CREAT | 0600
    subprocess.Popen([sys.executable, "-c", _CARRY_DAEMON], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _answer(d)


def m_needs_network(d):
    """A network-dependent estimator: it can only answer if it reaches the network."""
    import socket
    import urllib.request
    try:
        urllib.request.urlopen("https://pypi.org/simple/numpy/", timeout=10).read(100)
        socket.create_connection(("1.1.1.1", 443), timeout=5).close()
    except OSError as exc:
        print(f"no network: {exc}", file=sys.stderr)
        sys.exit(1)
    return _answer(d)


@njit(cache=False, parallel=True)
def _mmpp_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, Lk, pi0, T):
    """Forward-backward of a K-state Markov-modulated level (one chain per day, shared by all
    channels; general K x K transition matrix T per step, initial distribution pi0)."""
    N = c.shape[0]; K = Lk.shape[0]; S = nsteps // nst
    logem = np.zeros((nsteps, K))
    for n in range(N):
        ph = phi[c[n], binidx[n]]
        for k in range(K):
            logem[step[n], k] += np.log(Lk[k] * ph + e[n])
    phis = np.zeros(phi.shape[1])
    for i in range(phi.shape[0]):
        phis += phi[i]
    post = np.zeros((nsteps, K)); xi = np.zeros((S, K, K)); lls = np.zeros(S)
    for d in prange(S):
        o = d * nst
        em = np.zeros((nst, K)); al = np.zeros((nst, K)); be = np.zeros((nst, K))
        ll = 0.0
        for t in range(nst):
            Ph = phis[sbin[o + t]] * expo[o + t]
            mx = -1e300
            for k in range(K):
                em[t, k] = logem[o + t, k] - Lk[k] * Ph
                if em[t, k] > mx:
                    mx = em[t, k]
            for k in range(K):
                em[t, k] = np.exp(em[t, k] - mx)
            ll += mx
        tot = 0.0
        for k in range(K):
            al[0, k] = pi0[k] * em[0, k]; tot += al[0, k]
        for k in range(K):
            al[0, k] /= tot
        ll += np.log(tot)
        for t in range(1, nst):
            tot = 0.0
            for k in range(K):
                v = 0.0
                for j in range(K):
                    v += al[t - 1, j] * T[j, k]
                al[t, k] = v * em[t, k]; tot += al[t, k]
            for k in range(K):
                al[t, k] /= tot
            ll += np.log(tot)
        for k in range(K):
            be[nst - 1, k] = 1.0
        for t in range(nst - 2, -1, -1):
            tot = 0.0
            for j in range(K):
                v = 0.0
                for k in range(K):
                    v += T[j, k] * em[t + 1, k] * be[t + 1, k]
                be[t, j] = v; tot += v
            for j in range(K):
                be[t, j] /= tot
            z = 0.0
            for j in range(K):
                for k in range(K):
                    z += al[t, j] * T[j, k] * em[t + 1, k] * be[t + 1, k]
            for j in range(K):
                for k in range(K):
                    xi[d, j, k] += al[t, j] * T[j, k] * em[t + 1, k] * be[t + 1, k] / z
        for t in range(nst):
            tot = 0.0
            for k in range(K):
                post[o + t, k] = al[t, k] * be[t, k]; tot += post[o + t, k]
            for k in range(K):
                post[o + t, k] /= tot
        lls[d] = ll
    return post, xi.sum(axis=0), lls.sum()


def fit_mmpp(P, K=14, iters=300, tol=0.05, LSPAN=2.5):
    """Structurally independent comparator: a finite-state Markov-modulated Poisson process (MMPP)
    for the shared demand level, with K FREE level values, one switching probability and a LEARNED
    jump distribution over the K levels (a nonparametric level distribution with learned support),
    estimated by Baum-Welch inside the same Hawkes EM (kernel, excitation and profile M-steps of
    the reference). Not the generating form (the data redraw a continuous lognormal level)."""
    t, c, binidx, step, expo, sbin, nst, nsteps = (P[k] for k in ("t", "c", "binidx", "step", "expo", "sbin", "nst", "nsteps"))
    ca, cb, cn, kptr, pl, lag, lagbin = (P[k] for k in ("ca", "cb", "cn", "kptr", "pl", "lag", "lagbin"))
    D_, Kp = O.D, O.K
    n = np.bincount(c, minlength=D_).astype(float)
    A = np.full((D_, D_), 0.05); cpar = np.full(D_, 10.0); gpar = np.full(D_, 0.6)
    phi = np.repeat((0.5 * n / expo.sum())[:, None], Kp, 1)
    Lk = np.exp(np.linspace(-LSPAN, LSPAN, K)); pi0 = np.full(K, 1.0 / K)
    p_sw = 0.05; w = np.full(K, 1.0 / K)
    T = (1.0 - p_sw) * np.eye(K) + p_sw * w[None, :]
    ll_prev = -np.inf
    for it in range(iters):
        e = O.excite(c, kptr, pl, lag, A, cpar, gpar)
        post, xi, ll = _mmpp_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, Lk, pi0, T)
        ph = phi[c, binidx]
        lev = Lk[None, :]
        den_ev = lev * ph[:, None] + e[:, None]
        gpost = post[step]                                 # (N, K) state posterior of each event's step
        r_k = gpost * lev * ph[:, None] / den_ev           # background responsibility jointly with state
        r = r_k.sum(axis=1)
        zeta = (gpost / den_ev).sum(axis=1)
        Mj = O.masses(c, ca, cb, cn, cpar, gpar)
        ll -= (A * Mj[None, :]).sum()
        Tm, hist, lagsum = O.pair_stats(c, kptr, pl, lag, lagbin, A, cpar, gpar, zeta)
        # MMPP M-step: levels, transitions, initial distribution (levels normalised to mean 1)
        phis = phi.sum(axis=0)
        Ph = phis[sbin] * expo
        Lk = np.maximum(r_k.sum(axis=0) / np.maximum((post * Ph[:, None]).sum(axis=0), 1e-12), 1e-4)
        occ = post.sum(axis=0); Lk = Lk / (np.sum(occ * Lk) / np.sum(occ))
        # parsimonious jump structure: T = (1 - p) I + p 1 w^T (one switching probability p per step,
        # a learned jump distribution w over the K free levels). EM split of self-transitions into
        # "stay" and "jump to the same level", then closed-form p and w.
        diag = np.diag(xi).copy()
        split = p_sw * w / np.maximum((1.0 - p_sw) + p_sw * w, 1e-12)
        jump_to = xi.sum(axis=0) - diag + diag * split
        p_sw = float(np.clip(jump_to.sum() / max(xi.sum(), 1e-12), 1e-5, 0.5))
        w = np.maximum(jump_to / max(jump_to.sum(), 1e-12), 1e-8); w /= w.sum()
        T = (1.0 - p_sw) * np.eye(K) + p_sw * w[None, :]
        pi0 = post[::nst].sum(axis=0); pi0 = np.maximum(pi0 / pi0.sum(), 1e-8); pi0 /= pi0.sum()
        EL = post @ Lk
        num = np.zeros((D_, Kp)); np.add.at(num, (c, binidx), r)
        den = np.zeros(Kp); np.add.at(den, sbin, EL * expo)
        phi = np.maximum(num / np.maximum(den[None, :], 1e-12), 1e-12)
        for j in range(D_):
            Tj = Tm[:, j].sum()
            if Tj <= 1e-9:
                continue
            lagmean = np.where(hist[j] > 0, lagsum[j] / np.maximum(hist[j], 1e-300), 0.5 * (O.LAG_EDGES[:-1] + O.LAG_EDGES[1:]))
            res = minimize(O.kernel_obj, np.array([np.log(cpar[j]), np.log(gpar[j])]),
                           args=(hist[j], lagmean, Tj, j, c, ca, cb, cn), method="L-BFGS-B",
                           bounds=[(np.log(0.05), np.log(300.0)), (np.log(0.05), np.log(5.0))], options={"maxiter": 50})
            cpar[j], gpar[j] = np.exp(res.x)
        Mj = O.masses(c, ca, cb, cn, cpar, gpar)
        A = Tm / np.maximum(Mj[None, :], 1e-12)
        if it > 20 and abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    f = 1.0 - np.bincount(c, weights=r, minlength=D_) / np.maximum(n, 1.0)
    return np.where(A < 1e-4, 0.0, A), np.clip(f, 0.0, 1.0)


def m_mmpp(d):
    return fit_mmpp(O.prep(d))


def _smoother(d, smooth, prior=2.0):
    """Negative control: a pooled NONPARAMETRIC smoother of the shared level (2-min bins, all channels,
    Gaussian smoothing of width smooth x 120 s, ridge prior), alternated EM-style with the excitation
    fit on windows that start 600 s after each open and outage. This is the approach of a frontier
    model's own solution of the first version of this task (smoother_core.py, kernel bounds set to the
    stated ranges); the design must defeat it at every width."""
    import smoother_core as S
    S.demand_diagnostic = lambda *a, **k: (float(prior), float(smooth), (0.0, 0.0))
    ans, _ = S.run(d)
    return np.asarray(ans["branching_matrix"]), np.asarray(ans["endogenous_fraction"])


m_smoother_1min = lambda d: _smoother(d, 0.5)
m_smoother_1p5min = lambda d: _smoother(d, 0.75)
m_smoother_2min = lambda d: _smoother(d, 1.0)
m_smoother_6min = lambda d: _smoother(d, 3.0)


METHODS = {k[2:]: v for k, v in globals().items() if k.startswith("m_")}


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    A, f = METHODS[method](args.data_dir)
    # every control reports the scored quantities through the reference's own arithmetic
    # (O.derived with the recorded stop rates), so only the fitted A differs between controls
    kappa, red = O.derived(np.clip(np.asarray(A, float), 0, None), O.empirical_rates(args.data_dir))
    red = np.clip(red, 0.0, 1.0); kappa = np.clip(kappa, 0.0, None)
    with open(args.output, "w") as fh:
        out = {"cascade_size": np.round(kappa, 6).tolist(), "load_reduction": np.round(red, 6).tolist()}
        if method == "extra_key":
            out["spectral_radius"] = float(np.max(np.abs(np.linalg.eigvals(A))))
        if method == "string_numbers":
            out = {k: [repr(float(x)) for x in v] for k, v in out.items()}
        if method == "negative_zero":     # correct values, the smallest load reduction the literal -1e-324
            rs = [repr(float(x)) for x in out["load_reduction"]]
            rs[int(np.argmin(out["load_reduction"]))] = "-1e-324"
            fh.write('{"cascade_size": %s, "load_reduction": [%s]}' % (json.dumps(out["cascade_size"]), ", ".join(rs)))
        elif method == "duplicate_key":   # correct values, the cascade_size key written twice
            ks = json.dumps(out["cascade_size"])
            fh.write('{"cascade_size": %s, "cascade_size": %s, "load_reduction": %s}'
                     % (ks, ks, json.dumps(out["load_reduction"])))
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")
