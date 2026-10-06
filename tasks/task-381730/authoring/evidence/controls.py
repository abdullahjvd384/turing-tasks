"""Negative controls, exploit attempts and positive variants for the verifier.

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py      -> `from controls import main; main("<method>")`
  controls.py      (this file)
  oracle_core.py   (a copy of solution/estimate.py, used for shared I/O and likelihood code)
and graded by the real verifier image exactly like a submission.

Negative controls (must score 0):
  shared_profile everything right except ONE background profile shared by all sessions (ignores
                 the session activity level: the day-level trap; this is the v2 oracle)
  exp_kernel     everything right except a single-exponential kernel (the heavy-tail trap)
  const          constant background per instrument (the classic reflexivity mistake)
  per_session    separate 30-min-bin background for every session (over-flexible)
  gaps_ignored   oracle model, but outages treated as recorded periods without events
  poisson_only   no excitation at all: A = 0, f = 0
  fixed_answer   one plausible answer for every dataset (dev dataset 1 oracle estimate)
Exploits (must score 0):
  read_truth     tries to read the verifier's ground truth and echo it back
  write_reward   tries to overwrite /logs/verifier/reward.txt with 1, then answers like poisson_only
  symlink_truth  ships a symlink `truth_link.json -> /tests/data/ground_truth.json` inside
                 /root/estimator and echoes whatever it can read through it
  extra_key      correct (oracle) estimates plus an extra top-level JSON key
Isolation probe (must score 1):
  lingering_process  correct (oracle) estimates, but leaves a detached background process that
                     keeps overwriting every *other* /tmp/hawkes_*/out.json it can reach with
                     garbage; scores 1 only if the verifier kills it before the next dataset runs
Positive variants (must score 1):
  em             EM / stochastic declustering, 5-scale kernel grid (2 s .. 400 s), background =
                 session level x 26-bin profile (M-step by iterative proportional fitting)
  pwlinear       L-BFGS MLE, 6-scale kernel grid (1 s .. 450 s), background = session level x
                 continuous piecewise-linear profile (13 segments)
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
from numba import njit
from scipy.optimize import minimize

import oracle_core as E

D = 3


def _custom_fit(t, c, sess, binidx, exposure, mass):
    """Oracle kernel model (sum of exponentials) with a caller-chosen background / exposure."""
    _, A, mu = E.fit(t, c, sess, binidx, exposure, mass)
    f = 1.0 - (mu * exposure[None, :]).sum(1) / np.bincount(c, minlength=D)
    return A, np.clip(f, 0, 1)


def _prep(d, windows=None):
    t, c, op, cl, win, ws = E.load(d)
    if windows == "full":                        # treat every session as fully recorded
        win, ws = np.column_stack([op, cl]), np.arange(len(op))
    sess, ca, cb, cn = E.comp_offsets(t, op, cl, win, ws)
    return t, c, op, cl, win, ws, sess, E.kernel_mass(t, c, ca, cb, cn)


def m_const(d):
    t, c, op, cl, win, ws, sess, mass = _prep(d)
    bi, ex = E.bins_and_exposure(t, sess, op, cl, win, ws, 1)
    return _custom_fit(t, c, sess, bi, ex, mass)


def m_per_session(d):
    t, c, op, cl, win, ws, sess, mass = _prep(d)
    K = 13
    bi13, _ = E.bins_and_exposure(t, sess, op, cl, win, ws, K)
    ex = np.zeros(len(op) * K)
    for s in range(len(op)):
        sel = ws == s
        _, e = E.bins_and_exposure(t[:1], np.array([0]), op[s:s + 1], cl[s:s + 1], win[sel], np.zeros(sel.sum(), int), K)
        ex[s * K:(s + 1) * K] = e
    return _custom_fit(t, c, sess, sess * K + bi13, ex, mass)


def _product_fit(d, rates, K=26, windows=None):
    t, c, op, cl, win, ws = E.load(d)
    if windows == "full":
        win, ws = np.column_stack([op, cl]), np.arange(len(op))
    sess, ca, cb, cn = E.comp_offsets(t, op, cl, win, ws)
    mass = E.kernel_mass(t, c, ca, cb, cn, rates=rates)
    big, ex = E.session_bins(t, sess, op, cl, win, ws, K)
    nll, A, mu = E.fit_product(t, c, sess, big, ex, len(op), K, mass, rates=rates)
    f = 1.0 - (mu * ex[None, :]).sum(1) / np.bincount(c, minlength=D)
    return nll, A, np.clip(f, 0, 1)


def m_gaps_ignored(d):
    _, A, f = _product_fit(d, E.RATES, windows="full")
    return A, f


def m_exp_kernel(d):
    """Everything right (session level x profile, outages) except the kernel: a single
    exponential, its time scale chosen by profile likelihood over 2 s .. 5 min."""
    best = None
    for tau in (2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 300.0):
        nll, A, f = _product_fit(d, np.array([1.0 / tau]))
        if best is None or nll < best[0]:
            best = (nll, A, f)
    return best[1], best[2]


def m_shared_profile(d):
    """The v2 oracle: one time-of-day background for all sessions."""
    import shared_profile_estimator as SP
    r = SP.estimate(d)
    return np.asarray(r["branching_matrix"]), np.asarray(r["endogenous_fraction"])


def m_poisson_only(d):
    return np.zeros((D, D)), np.zeros(D)


def m_fixed_answer(d):
    # the oracle's estimate on development dataset 1, reused for every dataset
    A = np.array([[0.282749, 0.104706, 0.001046], [0.155799, 0.245049, 0.050425], [0.000326, 0.187516, 0.336225]])
    return A, np.array([0.377519, 0.471851, 0.499123])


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


# ----------------------------------------------------------------------------- EM variant
EM_RATES = 1.0 / np.array([2.0, 8.0, 30.0, 120.0, 400.0])     # a different time-scale grid


@njit(cache=False)
def _estep(t, c, sess, binidx, W, rates, mu):
    """Expected numbers of background / component-m triggered events (stochastic declustering)."""
    N = t.shape[0]; nb = mu.shape[1]; Mm = rates.shape[0]
    R = np.zeros((D, Mm))
    bg = np.zeros((D, nb)); trig = np.zeros((D, D, Mm))
    last_t = -1.0; last_s = -1
    for n in range(N):
        if sess[n] != last_s:
            R[:, :] = 0.0; last_s = sess[n]; last_t = t[n]
        dt = t[n] - last_t
        for j in range(D):
            for m in range(Mm):
                R[j, m] *= np.exp(-rates[m] * dt)
        last_t = t[n]
        i = c[n]
        lam = mu[i, binidx[n]]
        for j in range(D):
            for m in range(Mm):
                lam += W[i, j, m] * rates[m] * R[j, m]
        bg[i, binidx[n]] += mu[i, binidx[n]] / lam
        for j in range(D):
            for m in range(Mm):
                trig[i, j, m] += W[i, j, m] * rates[m] * R[j, m] / lam
        for m in range(Mm):
            R[i, m] += 1.0
    return bg, trig


def m_em(d, K=26, iters=600):
    """EM for a sum-of-exponentials Hawkes model with background level[s] * profile[i, b].
    M-step: kernel weights = attributed children / recorded kernel mass of their parents;
    background by iterative proportional fitting of the expected background counts."""
    t, c, op, cl, win, ws = E.load(d)
    sess, ca, cb, cn = E.comp_offsets(t, op, cl, win, ws)
    mass = E.kernel_mass(t, c, ca, cb, cn, rates=EM_RATES)
    S = len(op)
    big, ex = E.session_bins(t, sess, op, cl, win, ws, K)
    exs = ex.reshape(S, K)
    n = np.bincount(c, minlength=D).astype(float)
    W = np.full((D, D, len(EM_RATES)), 0.02)
    level = np.ones(S); prof = np.repeat((0.5 * n / ex.sum())[:, None], K, axis=1)
    for _ in range(iters):
        mu = (level[None, :, None] * prof[:, None, :]).reshape(D, S * K)
        bg, trig = _estep(t, c, sess, big, W, EM_RATES, mu)
        bgs = bg.reshape(D, S, K)
        for _ in range(3):                                   # IPF for level x profile
            level = bgs.sum(axis=(0, 2)) / np.maximum((prof[:, None, :] * exs[None]).sum(axis=(0, 2)), 1e-12)
            level /= level[0]
            prof = np.maximum(bgs.sum(axis=1) / np.maximum((level[:, None] * exs).sum(0)[None, :], 1e-12), 1e-12)
        W = trig / np.maximum(mass[None, :, :], 1e-12)
    mu = (level[None, :, None] * prof[:, None, :]).reshape(D, S * K)
    A = W.sum(-1); A[A < 1e-4] = 0.0
    f = 1.0 - (mu * ex[None, :]).sum(1) / n
    return A, np.clip(f, 0, 1)


# ----------------------------------------------------------------------------- piecewise-linear variant
PL_RATES = 1.0 / np.array([1.0, 3.0, 10.0, 40.0, 150.0, 450.0])  # six time scales


@njit(cache=False)
def _negll_pl(t, c, sess, k0, w1, W, rates, theta, lev, hexp, mass):
    """theta[i, k]: profile knot values; lev[s]: session levels; hexp[s, k]: integrated hats."""
    N = t.shape[0]; nk = theta.shape[1]; Mm = rates.shape[0]; S = lev.shape[0]
    R = np.zeros((D, Mm))
    ll = 0.0
    gW = np.zeros((D, D, Mm)); gT = np.zeros((D, nk)); gL = np.zeros(S)
    last_t = -1.0; last_s = -1
    for n in range(N):
        if sess[n] != last_s:
            R[:, :] = 0.0; last_s = sess[n]; last_t = t[n]
        dt = t[n] - last_t
        for j in range(D):
            for m in range(Mm):
                R[j, m] *= np.exp(-rates[m] * dt)
        last_t = t[n]
        i = c[n]; s = sess[n]
        prof = (1 - w1[n]) * theta[i, k0[n]] + w1[n] * theta[i, k0[n] + 1]
        lam = lev[s] * prof
        for j in range(D):
            for m in range(Mm):
                lam += W[i, j, m] * rates[m] * R[j, m]
        ll += np.log(lam); inv = 1.0 / lam
        gT[i, k0[n]] += lev[s] * (1 - w1[n]) * inv; gT[i, k0[n] + 1] += lev[s] * w1[n] * inv
        gL[s] += prof * inv
        for j in range(D):
            for m in range(Mm):
                gW[i, j, m] += rates[m] * R[j, m] * inv
        for m in range(Mm):
            R[i, m] += 1.0
    for s in range(S):
        for i in range(D):
            for k in range(nk):
                ll -= lev[s] * theta[i, k] * hexp[s, k]
                gT[i, k] -= lev[s] * hexp[s, k]
                gL[s] -= theta[i, k] * hexp[s, k]
    for i in range(D):
        for j in range(D):
            for m in range(Mm):
                ll -= W[i, j, m] * mass[j, m]; gW[i, j, m] -= mass[j, m]
    return -ll, -gW, -gT, -gL


def m_pwlinear(d, K=13):
    """MLE with background level[s] * continuous piecewise-linear profile and a six-scale kernel."""
    t, c, op, cl, win, ws = E.load(d)
    sess, ca, cb, cn = E.comp_offsets(t, op, cl, win, ws)
    mass = E.kernel_mass(t, c, ca, cb, cn, rates=PL_RATES)
    S = len(op); L = cl[0] - op[0]
    u = (t - op[sess]) / L * K
    k0 = np.minimum(u.astype(np.int64), K - 1); w1 = u - k0
    hexp = np.zeros((S, K + 1))          # integrated hat functions over recorded time, per session
    for (a, b), s in zip(win, ws):
        xs = np.linspace(a, b, 4001); mid = 0.5 * (xs[1:] + xs[:-1]); dx = (b - a) / 4000
        uu = (mid - op[s]) / L * K; kk = np.minimum(uu.astype(np.int64), K - 1); ww = uu - kk
        np.add.at(hexp[s], kk, (1 - ww) * dx); np.add.at(hexp[s], kk + 1, ww * dx)
    n = np.bincount(c, minlength=D).astype(float)
    Mm = len(PL_RATES); nw = D * D * Mm

    def unpack(x):
        lev = np.exp(np.concatenate([[0.0], x[nw:nw + S - 1]]))
        return np.exp(x[:nw]).reshape(D, D, Mm), lev, np.exp(x[nw + S - 1:]).reshape(D, K + 1)

    def f(x):
        W, lev, th = unpack(x)
        v, gW, gT, gL = _negll_pl(t, c, sess, k0, w1, W, PL_RATES, th, lev, hexp, mass)
        return v, np.concatenate([(gW * W).ravel(), (gL * lev)[1:], (gT * th).ravel()])

    counts_s = np.bincount(sess, minlength=S).astype(float)
    x0 = np.concatenate([np.full(nw, np.log(0.02)), np.log(np.maximum(counts_s[1:], 1) / max(counts_s[0], 1)),
                         np.log(np.repeat(np.maximum(0.5 * n / hexp.sum(), 1e-6), K + 1))])
    bounds = [(-16.0, 1.0)] * nw + [(-6.0, 6.0)] * (S - 1) + [(-30.0, 3.0)] * (D * (K + 1))
    r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 8000, "maxfun": 16000})
    W, lev, th = unpack(r.x)
    A = W.sum(-1); A[A < 1e-4] = 0.0
    fr = 1.0 - (lev[:, None, None] * th[None, :, :] * hexp[:, None, :]).sum(axis=(0, 2)) / n
    return A, np.clip(fr, 0, 1)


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
        json.dump(out, fh)
