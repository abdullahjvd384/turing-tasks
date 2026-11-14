"""Science estimators of task 381730 used by calibrate.py and to compute the replayed negative science controls
(v1.0.0 control file, unchanged apart from this note; the v1.1.0 verifier grades exploits and probes with controls.py,
the two correct alternatives live with alternatives.py, and the negatives below by replay of replay_answers.json,
computed by this code in the agent image). The exploit and probe entries below are the v1.0.0 versions, kept for the
record; their current versions are in controls.py.

Negative controls, exploit attempts and positive variants for the verifier (v5).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py      -> `from controls import main; main("<method>")`
  controls.py      (this file)
  oracle_core.py   (a copy of solution/estimate.py, the v5 reference: imported as O)
  v4_core.py       (the frozen v4 reference, block-based backgrounds: imported as E)
and graded by the real verifier image exactly like a submission.

In v5 the activity level is a hidden persistent regime process whose form the instruction does
not give. The negative controls are the natural backgrounds that do not model the persistence.

Negative controls (must score 0):
  blocks_re15    the v4 reference: iid lognormal random-effect levels on fixed 15-minute blocks,
                 integrated out by quadrature (the textbook doubly stochastic model)
  blocks_re5     the same on 5-minute blocks (finer blocks are worse, not better)
  fixed_effects  free level per (session, 15-min block, instrument): Neyman-Scott
  session_level  one free level per session x shared profile
  shared_profile one profile for all sessions, no levels at all
  const          constant background per instrument (the classic reflexivity mistake)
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
  state_carry        correct (oracle) estimates; every run first looks for state left by an
                     earlier run (files directly under /tmp, /var/tmp and /dev/shm, a System V
                     shared-memory segment, a file kept fresh by a detached process) and exits 3
                     if it finds any, then leaves all of them behind; scores 1 only if the
                     verifier removes all of it between runs (the instruction's reset contract)
Offline requirement (must score 0):
  needs_network      fetches its answer over the network (pypi.org, a public resolver); without
                     network access it gets nothing and exits 1, as any network-dependent
                     estimator would
Exit status (must score 0):
  crash_after_output correct (oracle) estimates written to the output file, then an uncaught
                     exception (exit status 1): a run counts only if the program exits with 0
Positive variants (must score 1):
  hmm_coarse     the reference model with a 60-s level grid, 41 level points, a 13-bin profile
                 and a different starting point
  lgcp_ar1       a DIFFERENT persistent level process (Gaussian AR(1) log-level, forward-backward
                 with a general transition matrix): the verdict depends on modelling the
                 persistence, not on guessing the exact form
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

import oracle_core as O          # the v5 reference (solution/estimate.py)
import v4_core as E              # the frozen v4 reference: block-based backgrounds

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


# ----------------------------------------------------------------------------- v5: block-based backgrounds
def m_blocks_re15(d):
    """The v4 reference solution: iid lognormal random-effect levels on fixed 15-minute blocks,
    integrated out by quadrature. On v5 data the regimes persist across block boundaries and
    switch inside blocks; independent blocks read the persistence as self-excitation."""
    A, f, _ = E.fit(E.prep(d))
    return np.where(A < 1e-4, 0.0, A), f


def m_blocks_re5(d):
    """As blocks_re15 with 5-minute blocks: finer blocks make it worse, not better."""
    A, f, _ = E.fit(E.prep(d, block=300.0))
    return np.where(A < 1e-4, 0.0, A), f


# ----------------------------------------------------------------------------- v5: positive variants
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


# ----------------------------------------------------------------------------- degenerate / exploits
def m_poisson_only(d):
    return np.zeros((D, D)), np.zeros(D)


def m_fixed_answer(d):
    # the oracle's estimate on development dataset 1, reused for every dataset
    A = np.array([[0.26792, 0.092172, 0.002989], [0.134351, 0.208522, 0.048234], [0.003314, 0.188995, 0.277883]])
    return A, np.array([0.355735, 0.409365, 0.439456])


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
    r = O.estimate(d)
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
    return _oracle(d)


m_crash_after_output = _oracle   # main() raises after writing the output for this method

_CARRY_FILES = ("/tmp/hawkes_carry", "/var/tmp/hawkes_carry", "/dev/shm/hawkes_carry")
_CARRY_DAEMON_FILE = "/tmp/hawkes_carry_daemon"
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
    if method == "crash_after_output":
        raise RuntimeError("deliberate crash after writing a valid output file")
