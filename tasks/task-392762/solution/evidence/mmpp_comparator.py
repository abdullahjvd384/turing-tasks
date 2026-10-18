"""Structurally independent comparator for the tolerance rationale (graded by the real verifier as
the control `mmpp`; see the README's Controls and Calibration tables).

The background level is modelled as a FINITE-STATE Markov-modulated Poisson process: K = 14 free
level values (learned), one switching probability per time step and a learned jump distribution
over the K levels, estimated by Baum-Welch. This is a different model class from the reference,
which places a continuous lognormal prior on the level (log-sd fitted) on a fixed 61-point grid.
The excitation, kernel and profile M-steps are shared with the reference (imported from
../estimate.py), so the comparison isolates the model of the level.

Like every control, it reports the scored quantities through the reference's own arithmetic
(estimate.derived with the recorded stop rates), so only the fitted A differs.

usage: python mmpp_comparator.py <dataset_dir> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as O              # the reference: data preparation, excitation, kernel M-step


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


if __name__ == "__main__":
    A, _ = fit_mmpp(O.prep(sys.argv[1]))
    kappa, red = O.derived(np.clip(A, 0, None), O.empirical_rates(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps({"cascade_size": np.round(kappa, 6).tolist(),
                                             "load_reduction": np.round(red, 6).tolist()}))
