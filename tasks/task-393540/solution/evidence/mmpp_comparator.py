"""Structurally independent comparator for the tolerance rationale (graded by the real verifier as
the control `mmpp`; see the README's Controls and Calibration tables).

The platform-load level is modelled as a FINITE-STATE Markov-modulated Poisson process: K = 14
free level values (learned), one switching probability per 30-s step and a learned jump distribution
over the K levels, estimated by Baum-Welch. This is a different model class from the reference,
which places a continuous lognormal prior on the level (log-sd fitted) on a fixed 61-point grid.
The errors that the sampled logging dropped (and those that occurred during outages) are imputed with
the reference's block move, given a level path drawn from THIS model's posterior; excitation, kernel
and profile M-steps are shared with the reference (imported from ../estimate.py), so the comparison
isolates the model of the level. The estimate averages twice as many stochastic-EM iterations as the
reference, because the finite-state level adds Monte Carlo noise of its own.

usage: python mmpp_comparator.py <dataset_dir> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
from numba import njit, prange

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as O              # noqa: E402  the reference: data, excitation, kernel, block move


@njit(cache=False, parallel=True)
def _mmpp_posterior(c, binidx, step, e, phi, PH, nst, nsteps, Lk, pi0, T, unif):
    """Forward-backward of a K-state Markov-modulated level (one chain per night, shared by all types;
    K x K transition matrix T per step, initial distribution pi0; PH[step]: summed background exposure
    of the three types at level 1), plus one state path drawn by backward sampling (as level values)."""
    N = c.shape[0]; K = Lk.shape[0]; S = nsteps // nst
    logem = np.zeros((nsteps, K))
    for n in range(N):
        ph = phi[c[n], binidx[n]]
        for k in range(K):
            logem[step[n], k] += np.log(Lk[k] * ph + e[n])
    post = np.zeros((nsteps, K)); xi = np.zeros((S, K, K)); lls = np.zeros(S); path = np.zeros(nsteps)
    for d in prange(S):
        o = d * nst
        em = np.zeros((nst, K)); al = np.zeros((nst, K)); be = np.zeros((nst, K))
        ll = 0.0
        for t in range(nst):
            Ph = PH[o + t]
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


class LevelMMPP:
    """Finite-state level: K free values, T = (1 - p) I + p 1 w^T (one switching probability per step and a
    learned jump distribution w), initial distribution pi0; Baum-Welch updates after every E-step."""
    def __init__(self, K=14, LSPAN=2.5):
        self.Lk = np.exp(np.linspace(-LSPAN, LSPAN, K)); self.pi0 = np.full(K, 1.0 / K)
        self.p_sw = 0.05; self.w = np.full(K, 1.0 / K)
        self.T = (1.0 - self.p_sw) * np.eye(K) + self.p_sw * self.w[None, :]

    def posterior(self, c, binidx, step, e, phi, PH, st, rng):
        post, xi, ll, path = _mmpp_posterior(c, binidx, step, e, phi, PH, st.nst, st.nsteps,
                                             self.Lk, self.pi0, self.T, rng.uniform(size=st.nsteps))
        ph = phi[c, binidx]
        lev = self.Lk[None, :]
        den_ev = lev * ph[:, None] + e[:, None]
        gpost = post[step]
        r_k = gpost * lev * ph[:, None] / den_ev
        r = r_k.sum(axis=1)
        zeta = (gpost / den_ev).sum(axis=1)
        EL = post @ self.Lk
        # Baum-Welch M-step of the level model (for the next E-step)
        Lk = np.maximum(r_k.sum(axis=0) / np.maximum((post * PH[:, None]).sum(axis=0), 1e-12), 1e-4)
        occ = post.sum(axis=0); self.Lk = Lk / (np.sum(occ * Lk) / np.sum(occ))
        # parsimonious jump structure: EM split of self-transitions into "stay" and "jump to the same
        # level", then closed-form p and w
        diag = np.diag(xi).copy()
        split = self.p_sw * self.w / np.maximum((1.0 - self.p_sw) + self.p_sw * self.w, 1e-12)
        jump_to = xi.sum(axis=0) - diag + diag * split
        self.p_sw = float(np.clip(jump_to.sum() / max(xi.sum(), 1e-12), 1e-5, 0.5))
        w = np.maximum(jump_to / max(jump_to.sum(), 1e-12), 1e-8); self.w = w / w.sum()
        K = len(self.Lk)
        self.T = (1.0 - self.p_sw) * np.eye(K) + self.p_sw * self.w[None, :]
        pi0 = post[::st.nst].sum(axis=0); pi0 = np.maximum(pi0 / pi0.sum(), 1e-8); self.pi0 = pi0 / pi0.sum()
        return r, zeta, EL, path, ll

    def describe(self):
        return f"mmpp K={len(self.Lk)} dwell={O.DT / self.p_sw:.0f}s"


def estimate(data_dir, verbose=False):
    return O.estimate(data_dir, seed=7, avg=2 * O.AVG, level=LevelMMPP(), verbose=verbose)


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(estimate(sys.argv[1])))
