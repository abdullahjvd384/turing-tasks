"""Structurally independent comparator `independent` of #392708 (run LIVE by the real verifier; README,
Verification).

The hidden activity level of each instrument is a FINITE-STATE Markov-modulated Poisson process: 8 free level
values and a free 8 x 8 transition matrix per 60-s step, re-estimated by one Baum-Welch pass per sweep (weak
Dirichlet prior on every row) from the exogenous primary trades of the current labelling, with the stated
persistence imposed (probability of leaving a state within one step at most 60 / 1200); the path used by the role
sweep is drawn from this model's posterior. This is a different model class from the reference's fixed 41-point
log grid with a parametric keep-or-redraw transition: free values and a general transition matrix represent abrupt
jumps and gradual drift alike. The role sampler and the burst / kernel M-steps are the reference's (altcore.py);
the impact exponent is fitted on a fixed grid; 400 sweeps from seed 1, the second half averaged.

usage: python mmpp_comparator.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import altcore  # noqa: E402

KS = 8
LEAVE_MAX = 60.0 / 1200.0


@njit(cache=False)
def baum_welch(cnt, expo, Lk, P, pi0, u, path):
    """One pass for one instrument: counts cnt[s] ~ Poisson(Lk[state] expo[s]). Draws a path (backward
    sampling with uniforms u) into `path` and returns the expected state occupancy, counts and transitions."""
    ns = cnt.shape[0]
    K = Lk.shape[0]
    fw = np.empty((ns, K))
    bw = np.empty((ns, K))
    em = np.empty((ns, K))
    for s in range(ns):
        best = -1e300
        for k in range(K):
            x = cnt[s] * np.log(Lk[k]) - Lk[k] * expo[s]
            em[s, k] = x
            if x > best:
                best = x
        for k in range(K):
            em[s, k] = np.exp(em[s, k] - best)
    z = 0.0
    for k in range(K):
        fw[0, k] = pi0[k] * em[0, k]
        z += fw[0, k]
    for k in range(K):
        fw[0, k] /= z
    for s in range(1, ns):
        z = 0.0
        for k in range(K):
            a = 0.0
            for r in range(K):
                a += fw[s - 1, r] * P[r, k]
            fw[s, k] = a * em[s, k]
            z += fw[s, k]
        for k in range(K):
            fw[s, k] /= z
    for k in range(K):
        bw[ns - 1, k] = 1.0
    for s in range(ns - 2, -1, -1):
        z = 0.0
        for k in range(K):
            a = 0.0
            for r in range(K):
                a += P[k, r] * em[s + 1, r] * bw[s + 1, r]
            bw[s, k] = a
            z += a
        for k in range(K):
            bw[s, k] /= z
    occ = np.zeros(K)
    num = np.zeros(K)
    den = np.zeros(K)
    xi = np.zeros((K, K))
    for s in range(ns):
        z = 0.0
        for k in range(K):
            z += fw[s, k] * bw[s, k]
        for k in range(K):
            g = fw[s, k] * bw[s, k] / z
            occ[k] += g
            num[k] += g * cnt[s]
            den[k] += g * expo[s]
        if s + 1 < ns:
            zz = 0.0
            for k in range(K):
                for r in range(K):
                    zz += fw[s, k] * P[k, r] * em[s + 1, r] * bw[s + 1, r]
            for k in range(K):
                for r in range(K):
                    xi[k, r] += fw[s, k] * P[k, r] * em[s + 1, r] * bw[s + 1, r] / zz
    # backward sampling of one path
    acc = 0.0
    cur = K - 1
    for k in range(K):
        acc += fw[ns - 1, k]
        if u[ns - 1] <= acc:
            cur = k
            break
    path[ns - 1] = cur
    wq = np.empty(K)
    for s in range(ns - 2, -1, -1):
        z = 0.0
        for k in range(K):
            wq[k] = fw[s, k] * P[k, cur]
            z += wq[k]
        x = u[s] * z
        acc = 0.0
        nxt = K - 1
        for k in range(K):
            acc += wq[k]
            if x <= acc:
                nxt = k
                break
        cur = nxt
        path[s] = cur
    return occ, num, den, xi


class MMPPLevel:
    def init(self, shape):
        D = shape[0]
        self.D = D
        self.Lk = np.tile(np.exp(np.linspace(-1.5, 1.5, KS)), (D, 1))
        P = np.full((KS, KS), 0.01 / (KS - 1))
        np.fill_diagonal(P, 0.99)
        self.P = np.tile(P[None], (D, 1, 1))
        self.pi0 = np.full((D, KS), 1.0 / KS)
        self.path = np.zeros(shape, np.int64)
        self.stats = None

    def sample(self, n_exo, prof_step, rng):
        self.stats = []
        u = rng.uniform(size=n_exo.shape)
        for i in range(self.D):
            self.stats.append(baum_welch(n_exo[i], prof_step[i], self.Lk[i], self.P[i], self.pi0[i], u[i],
                                         self.path[i]))
        # one level table for the role sweep: instrument i's state k is entry i * KS + k
        lev = self.Lk.ravel().copy()
        li = self.path + (np.arange(self.D) * KS)[:, None]
        return lev, li

    def update(self):
        for i, (occ, num, den, xi) in enumerate(self.stats):
            Lk = (num + 0.1) / (den + 0.1)
            P = xi + 0.5 / KS + np.eye(KS) * 0.5
            P /= P.sum(1, keepdims=True)
            stay = np.diag(P).copy()
            low = stay < 1.0 - LEAVE_MAX
            if low.any():
                for k in np.flatnonzero(low):
                    off = P[k].copy()
                    off[k] = 0.0
                    P[k] = off / off.sum() * LEAVE_MAX
                    P[k, k] = 1.0 - LEAVE_MAX
            o = np.argsort(Lk)
            self.Lk[i] = np.maximum(Lk[o], 1e-3)
            self.P[i] = P[np.ix_(o, o)]
            self.pi0[i] = (occ / occ.sum())[o]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    res = altcore.fit(a.data_dir, MMPPLevel(), sweeps=400, seed=1)
    with open(a.output, "w") as fh:
        json.dump(res, fh, indent=1)
