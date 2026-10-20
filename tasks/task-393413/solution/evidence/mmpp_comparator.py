"""Structurally independent comparator for the tolerance rationale (graded by the real verifier as
the control `mmpp`; see the README's Controls and Calibration tables).

The market-activity level is modelled as a FINITE-STATE Markov-modulated Poisson process: K = 14 free
level values (learned), one switching probability per 30-s step and a learned jump distribution
over the K levels, estimated by Baum-Welch. This is a different model class from the reference,
which places a continuous lognormal prior on the level (log-sd fitted) on a fixed 61-point grid.
The latent times of the polled alerts and the latent types of the unmapped ones are imputed with the
reference's Metropolis-within-Gibbs move, given a level path drawn from THIS model's posterior; excitation, kernel and profile M-steps are shared with
the reference (imported from ../estimate.py), so the comparison isolates the model of the level.
The estimate averages 80 stochastic-EM iterations (twice the reference's 40), because the finite-state
level adds Monte Carlo noise of its own.

usage: python mmpp_comparator.py <dataset_dir> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as O              # noqa: E402  the reference: data, excitation, kernel, latent-time move


@njit(cache=False, parallel=True)
def _mmpp_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, Lk, pi0, T, unif):
    """Forward-backward of a K-state Markov-modulated level (one chain per session, shared by all
    types; K x K transition matrix T per step, initial distribution pi0), plus one state path drawn
    by backward sampling (returned as level values)."""
    N = c.shape[0]; K = Lk.shape[0]; S = nsteps // nst
    logem = np.zeros((nsteps, K))
    for n in range(N):
        ph = phi[c[n], binidx[n]]
        for k in range(K):
            logem[step[n], k] += np.log(Lk[k] * ph + e[n])
    phis = np.zeros(phi.shape[1])
    for i in range(phi.shape[0]):
        phis += phi[i]
    post = np.zeros((nsteps, K)); xi = np.zeros((S, K, K)); lls = np.zeros(S); path = np.zeros(nsteps)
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
        # backward sampling of one state path
        acc = 0.0; qs = K - 1
        for k in range(K):
            acc += al[nst - 1, k]
            if acc >= unif[o + nst - 1]:
                qs = k
                break
        path[o + nst - 1] = Lk[qs]
        w = np.zeros(K)
        for t in range(nst - 2, -1, -1):
            tot = 0.0
            for j in range(K):
                w[j] = al[t, j] * T[j, qs]; tot += w[j]
            acc = 0.0; qn = K - 1
            for j in range(K):
                acc += w[j] / tot
                if acc >= unif[o + t]:
                    qn = j
                    break
            qs = qn
            path[o + t] = Lk[qs]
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
    return post, xi.sum(axis=0), lls.sum(), path


def fit_mmpp(data_dir, K=14, LSPAN=2.5, seed=7, warm=O.WARM, burn=O.BURN, avg=2 * O.AVG):
    t_rec, c0, opens, closes, win, win_sess, lo0, hi0 = O.load(data_dir)
    st = O.Static(opens, closes, win, win_sess)
    rng = np.random.default_rng(seed)
    unk0 = c0 == O.UNMAPPED
    n_map = np.bincount(c0[~unk0], minlength=O.D).astype(float)
    p1 = n_map[1] / max(n_map[1] + n_map[2], 1.0)
    c0 = np.where(unk0, np.where(rng.uniform(0.0, 1.0, len(c0)) < p1, 1, 2), c0).astype(np.int64)
    islat0 = np.isin(c0, O.POLLED)
    wd0 = np.where(islat0, hi0 - lo0, 0.0)
    marg = float(wd0.max()) + 1.0
    u0 = np.where(islat0, lo0 + wd0 * rng.uniform(0.0, 1.0, len(t_rec)), t_rec)
    order = np.argsort(u0, kind="stable")
    u, c, islat, unk, lo_k, wd_k = u0[order], c0[order], islat0[order], unk0[order], lo0[order], wd0[order]
    D_, Kp = O.D, O.K
    n = np.bincount(c, minlength=D_).astype(float)
    A = np.full((D_, D_), 0.05); cpar = np.full(D_, 10.0); gpar = np.full(D_, 0.6)
    phi = np.repeat((0.5 * n / st.expo.sum())[:, None], Kp, 1)
    Lk = np.exp(np.linspace(-LSPAN, LSPAN, K)); pi0 = np.full(K, 1.0 / K)
    p_sw = 0.05; w = np.full(K, 1.0 / K)
    T = (1.0 - p_sw) * np.eye(K) + p_sw * w[None, :]
    accA = np.zeros((D_, D_)); accR = np.zeros(D_); accN = np.zeros(D_); nacc = 0
    total = warm + burn + avg
    for it in range(total):
        P = O.prep(u, c, st)
        binidx, step = P["binidx"], P["step"]
        e = O.excite(c, P["kptr"], P["pl"], P["lag"], A, cpar, gpar)
        post, xi, ll, path = _mmpp_posterior(c, binidx, step, e, phi, st.expo, st.sbin, st.nst, st.nsteps,
                                             Lk, pi0, T, rng.uniform(size=st.nsteps))
        ph = phi[c, binidx]
        lev = Lk[None, :]
        den_ev = lev * ph[:, None] + e[:, None]
        gpost = post[step]
        r_k = gpost * lev * ph[:, None] / den_ev
        r = r_k.sum(axis=1)
        zeta = (gpost / den_ev).sum(axis=1)
        Tm, hist, lagsum = O.pair_stats(c, P["kptr"], P["pl"], P["lag"], P["lagbin"], A, cpar, gpar, zeta)
        phis = phi.sum(axis=0)
        Ph = phis[st.sbin] * st.expo
        Lk = np.maximum(r_k.sum(axis=0) / np.maximum((post * Ph[:, None]).sum(axis=0), 1e-12), 1e-4)
        occ = post.sum(axis=0); Lk = Lk / (np.sum(occ * Lk) / np.sum(occ))
        # parsimonious jump structure T = (1 - p) I + p 1 w^T: EM split of self-transitions into
        # "stay" and "jump to the same level", then closed-form p and w
        diag = np.diag(xi).copy()
        split = p_sw * w / np.maximum((1.0 - p_sw) + p_sw * w, 1e-12)
        jump_to = xi.sum(axis=0) - diag + diag * split
        p_sw = float(np.clip(jump_to.sum() / max(xi.sum(), 1e-12), 1e-5, 0.5))
        w = np.maximum(jump_to / max(jump_to.sum(), 1e-12), 1e-8); w /= w.sum()
        T = (1.0 - p_sw) * np.eye(K) + p_sw * w[None, :]
        pi0 = post[::st.nst].sum(axis=0); pi0 = np.maximum(pi0 / pi0.sum(), 1e-8); pi0 /= pi0.sum()
        EL = post @ Lk
        num = np.zeros((D_, Kp)); np.add.at(num, (c, binidx), r)
        den = np.zeros(Kp); np.add.at(den, st.sbin, EL * st.expo)
        phi = np.maximum(num / np.maximum(den[None, :], 1e-12), 1e-12)
        for j in range(D_):
            Tj = Tm[:, j].sum()
            if Tj <= 1e-9:
                continue
            lagmean = np.where(hist[j] > 0, lagsum[j] / np.maximum(hist[j], 1e-300), 0.5 * (O.LAG_EDGES[:-1] + O.LAG_EDGES[1:]))
            res = minimize(O.kernel_obj, np.array([np.log(cpar[j]), np.log(gpar[j])]),
                           args=(hist[j], lagmean, Tj, j, c, P["ca"], P["cb"], P["cn"]), method="L-BFGS-B",
                           bounds=[(np.log(3.0), np.log(30.0)), (np.log(0.4), np.log(0.9))], options={"maxiter": 50})
            cpar[j], gpar[j] = np.exp(res.x)
        Mj = O.masses(c, P["ca"], P["cb"], P["cn"], cpar, gpar)
        A = Tm / np.maximum(Mj[None, :], 1e-12)
        if it >= warm + burn:
            accA += A; accR += np.bincount(c, weights=r, minlength=D_); accN += np.bincount(c, minlength=D_); nacc += 1
        if it >= warm - 1 and it < total - 1:
            cur = u.copy()
            nmh = int(islat.sum() + unk.sum()) * O.MH_STEPS
            O.gibbs_sweep(u, cur, c, P["sess"], islat, unk, lo_k, wd_k, marg, st.opens, st.win, st.win_sess, A, cpar,
                          gpar, phi, path, st.nst, st.L, rng.uniform(size=(nmh, 3)), O.MH_STEPS, True, True)
            order = np.argsort(cur, kind="stable")
            u, c, islat, unk, lo_k, wd_k = cur[order], c[order], islat[order], unk[order], lo_k[order], wd_k[order]
    A = accA / nacc
    f = 1.0 - accR / np.maximum(accN, 1.0)
    return np.where(A < 1e-4, 0.0, A), np.clip(f, 0.0, 1.0)


def estimate(data_dir):
    A, f = fit_mmpp(data_dir)
    return {"branching_matrix": A.round(6).tolist(), "endogenous_fraction": f.round(6).tolist()}


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(estimate(sys.argv[1])))
