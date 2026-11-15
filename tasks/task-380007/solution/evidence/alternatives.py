"""Two correct alternatives to the reference (informed-trade-reflexivity, task 380007), run LIVE in the verifier.

Both reuse the reference's role sampler (`sweep`: exogenous primary / leg / evoked primary, with the cause-dependent
fertility factors and the decision flips the stated model implies) and its kernel code, imported from a copy of
solution/estimate.py shipped next to this file as ref_core.py. They differ from the reference in the level model,
in how BX and kappa are obtained, in the fraction estimator, and in the number of sweeps and the seed:

  ar    each factor of L_i = C D_i a log-AR(1) process on a 41-point grid over +-3.5 times its log-sd (rescaled every
        sweep) with the banded discretised Gaussian transition matrix, coefficient and spread estimated from the
        sampled paths; BX and kappa by the reference's M-step; Rao-Blackwellised fractions; 320 sweeps, seed 23.
  mmpp  the structurally independent comparator: each factor an 8-state Markov-modulated process with FREE state
        values and a FREE 8 x 8 transition matrix (one law for the three instrument factors); BX and kappa are NOT
        maximised but DRAWN every sweep from their conditional Gamma posteriors (a data-augmentation Gibbs sampler,
        reported as posterior means over the second half); fractions are the shares of the sampled causes (no
        Rao-Blackwellisation); 360 sweeps, seed 11.
  (reference: Markov refresh factors, M-step for BX and kappa, Rao-Blackwellised fractions, 300 sweeps, seed 0)

usage (in a directory holding ref_core.py): python3 alternatives.py --level ar|mmpp --data-dir D --output F
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import sys

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_core as rc  # noqa: E402

D = rc.D
DT = rc.DT


@njit(cache=False)
def ffbs_matrix(cnt, E, vals, P, init, ua, path, lo, hi):
    """FFBS of a finite-state factor with transition matrix P (row = from), one path per row of cnt, Poisson counts
    with mean vals[q] * E[r, s] per step (E the exposure). Column b of P is used on rows lo[b]..hi[b] only (band(): the entries outside are
    below 1e-17 of the column's largest, so every sum equals the full one to double precision). Fills path (rows x
    steps) with sampled state indices; returns transition counts."""
    R = cnt.shape[0]; nst = cnt.shape[1]; Q = vals.shape[0]
    lv = np.log(vals)
    F = np.empty((nst, Q)); trans = np.zeros((Q, Q))
    for i in range(R):
        for s in range(nst):
            e = E[i, s]
            top = -1e300
            for a in range(Q):
                v = cnt[i, s] * lv[a] - vals[a] * e
                F[s, a] = v
                if v > top:
                    top = v
            for a in range(Q):
                F[s, a] = np.exp(F[s, a] - top)
        z = 0.0
        for a in range(Q):
            F[0, a] *= init[a]; z += F[0, a]
        for a in range(Q):
            F[0, a] /= z
        for s in range(1, nst):
            z = 0.0
            for b in range(Q):
                pr = 0.0
                for a in range(lo[b], hi[b] + 1):
                    pr += F[s - 1, a] * P[a, b]
                F[s, b] *= pr; z += F[s, b]
            for b in range(Q):
                F[s, b] /= z
        x = ua[i, nst - 1]; acc = 0.0; cur = Q - 1
        for a in range(Q):
            acc += F[nst - 1, a]
            if x <= acc:
                cur = a; break
        path[i, nst - 1] = cur
        for s in range(nst - 2, -1, -1):
            z = 0.0
            for a in range(lo[cur], hi[cur] + 1):
                z += F[s, a] * P[a, cur]
            x = ua[i, s] * z; acc = 0.0; nxt = hi[cur]
            for a in range(lo[cur], hi[cur] + 1):
                acc += F[s, a] * P[a, cur]
                if x <= acc:
                    nxt = a; break
            trans[nxt, cur] += 1.0
            cur = nxt
            path[i, s] = cur
    return trans


def band(P, rel=1e-17):
    """Row range per column of P holding every entry above rel x the column's largest."""
    keep = P >= rel * P.max(axis=0, keepdims=True)
    idx = np.arange(P.shape[0])[:, None]
    lo = np.where(keep, idx, P.shape[0]).min(axis=0)
    hi = np.where(keep, idx, -1).max(axis=0)
    return lo.astype(np.int64), hi.astype(np.int64)


class ARComponent:
    """One factor: log X follows a stationary AR(1) per 60-s step, discretised on a 41-point grid over +-3.5 times its
    current log-sd (banded Gaussian transition), coefficient and spread estimated from the sampled paths. The grid
    scales with the spread so the 60-s innovation (about 0.2 log-sd) always spans more than one grid step; a fixed
    grid coarser than the innovation freezes the sampled path and collapses a small factor's spread."""
    Q = 41
    SPAN = 3.5

    def __init__(self, rows, nst):
        self.a = float(np.exp(-DT / 1800.0)); self.sd = 0.4
        self._grid()
        self.path_idx = np.full((rows, nst), self.Q // 2, np.int64)

    def _grid(self):
        self.x = np.linspace(-self.SPAN, self.SPAN, self.Q) * self.sd; self.vals = np.exp(self.x)

    def _matrix(self):
        mu = self.a * self.x[:, None]
        s = self.sd * np.sqrt(max(1.0 - self.a * self.a, 1e-8))
        P = np.exp(-0.5 * ((self.x[None, :] - mu) / s) ** 2)
        P /= P.sum(1, keepdims=True)
        init = np.exp(-0.5 * (self.x / self.sd) ** 2); init /= init.sum()
        return P, init

    def values(self):
        return self.vals[self.path_idx]

    def sample(self, cnt, E, rng):
        self._grid()                                 # grid for the current spread (the path is redrawn in full)
        P, init = self._matrix()
        lo, hi = band(P)
        ffbs_matrix(cnt, E, self.vals, P, init, rng.uniform(size=cnt.shape), self.path_idx, lo, hi)
        out = self.values()
        z = self.x[self.path_idx]
        z = z - z.mean(axis=1, keepdims=True)
        num = float(np.sum(z[:, 1:] * z[:, :-1])); den = float(np.sum(z[:, :-1] ** 2))
        self.a = float(min(max(num / max(den, 1e-12), 0.5), 0.9999))
        self.sd = float(min(max(z.std(), 0.05), 1.5))
        return out

    def summary(self):
        return {"ar_coef_per_step": round(self.a, 5), "log_sd": round(self.sd, 3)}


class MMPPComponent:
    """One factor: an 8-state Markov-modulated value, free values (geometric mean fixed at 1; the daily profile
    carries the scale) and a free transition matrix (sampled transitions + pseudo-counts on a diagonal-heavy prior)."""
    K = 8

    def __init__(self, rows, nst):
        self.vals = np.exp(np.linspace(-1.2, 1.2, self.K))
        stay = 1.0 - DT / 1800.0
        self.P = np.full((self.K, self.K), (1.0 - stay) / (self.K - 1)); np.fill_diagonal(self.P, stay)
        self.init = np.full(self.K, 1.0 / self.K)
        self.path_idx = np.full((rows, nst), self.K // 2, np.int64)

    def values(self):
        return self.vals[self.path_idx]

    def sample(self, cnt, E, rng):
        full = (np.zeros(self.K, np.int64), np.full(self.K, self.K - 1, np.int64))
        trans = ffbs_matrix(cnt, E, self.vals, self.P, self.init, rng.uniform(size=cnt.shape), self.path_idx, *full)
        prior = np.full((self.K, self.K), 0.5 / (self.K - 1)); np.fill_diagonal(prior, 20.0)
        T = trans + prior
        self.P = T / T.sum(1, keepdims=True)
        occ = np.bincount(self.path_idx.ravel(), minlength=self.K).astype(float) + 1.0
        self.init = occ / occ.sum()
        # free values: Poisson MLE per state from counts and exposure
        expo = np.zeros(self.K); hits = np.zeros(self.K)
        np.add.at(expo, self.path_idx.ravel(), E.ravel())
        np.add.at(hits, self.path_idx.ravel(), cnt.ravel())
        v = (hits + 0.5) / (expo + 0.5)              # half a pseudo-event at value 1: no empty state collapses
        self.vals = v / np.exp(np.mean(np.log(v)))
        return self.values()

    def summary(self):
        return {"mmpp_values": self.vals.round(3).tolist(), "mmpp_stay": np.diag(self.P).round(4).tolist()}


class ARLevel(rc.FactorLevel):
    """L_i = C D_i (the stated structure) with log-AR(1) factors."""
    name = "ar"
    component = ARComponent


class MMPPLevel(rc.FactorLevel):
    """L_i = C D_i (the stated structure) with free 8-state Markov-modulated factors."""
    name = "mmpp"
    component = MMPPComponent


def fit(data_dir, level):
    if level == "ar":
        est, diag = rc.fit(data_dir, sweeps=320, seed=23, level_model=ARLevel)
    else:
        est, diag = rc.fit(data_dir, sweeps=360, seed=11, level_model=MMPPLevel, count_fractions=True, draw=True)
    return est, diag


def main(level, argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default=level, choices=["ar", "mmpp"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    est, _ = fit(a.data_dir, a.level)
    with open(a.output, "w") as fh:
        json.dump(rc.answer(est), fh, indent=1)


if __name__ == "__main__":
    main(None)
