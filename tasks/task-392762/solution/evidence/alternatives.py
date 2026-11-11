"""Two correct alternatives to the reference (anticipated-block-reflexivity, task 392762), run LIVE in the verifier.

Both reuse the reference's role sampler (`sweep`: exogenous / leg / evoked / anticipatory roles with the Janossy and
non-local anticipation factors the stated model implies) and its kernel code, imported from a copy of
solution/estimate.py shipped next to this file as ref_core.py. They differ from the reference in the level model,
the number of sweeps, the seed and (mmpp) the fraction estimator:

  level  ar:   a log-AR(1) level on a 41-point grid with the FULL discretised Gaussian transition matrix, its
               coefficient and spread estimated from the sampled paths;
         mmpp: an 8-state Markov-modulated level with FREE state values and a FREE 8 x 8 transition matrix
               (updated from the sampled paths), one law for the three instruments;
         (reference: Markov refresh process, keep-or-redraw from a log-normal prior)
  fractions  ar: Rao-Blackwellised role probabilities, as in the reference;
             mmpp: shares of the sampled roles (no Rao-Blackwellisation);
  sweeps / seed: ar 320 sweeps seed 23; mmpp 360 sweeps seed 11 (reference: 400, seed 0).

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
def ffbs_matrix(cnt, phi, sbin, vals, P, init, ua, path, lo, hi):
    """FFBS of a finite-state level with transition matrix P (row = from) and Poisson counts with mean
    vals[q] * phi * DT per step. Column b of P is used on rows lo[b]..hi[b] only (band(): the entries outside are
    below 1e-17 of the column's largest, so every sum equals the full one to double precision). Fills path (D x
    steps) with sampled state indices; returns transition counts."""
    nst = cnt.shape[1]; Q = vals.shape[0]
    lv = np.log(vals)
    F = np.empty((nst, Q)); trans = np.zeros((Q, Q))
    for i in range(D):
        for s in range(nst):
            e = phi[i, sbin[s]] * DT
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


class ARLevel:
    """log L follows a stationary AR(1) per 60-s step, discretised on a 41-point grid (full transition matrix)."""
    name = "ar"

    def __init__(self, nst):
        self.x = np.linspace(-2.7, 2.7, 41); self.vals = np.exp(self.x)
        self.a = float(np.exp(-DT / 1800.0)); self.sd = 0.5
        self.path_idx = np.full((D, nst), 20, np.int64)

    def _matrix(self):
        mu = self.a * self.x[:, None]
        s = self.sd * np.sqrt(max(1.0 - self.a * self.a, 1e-8))
        P = np.exp(-0.5 * ((self.x[None, :] - mu) / s) ** 2)
        P /= P.sum(1, keepdims=True)
        init = np.exp(-0.5 * (self.x / self.sd) ** 2); init /= init.sum()
        return P, init

    def path(self):
        return self.vals[self.path_idx]

    def update(self, cnt, phi, sbin, rng):
        P, init = self._matrix()
        lo, hi = band(P)
        ffbs_matrix(cnt, phi, sbin, self.vals, P, init, rng.uniform(size=cnt.shape), self.path_idx, lo, hi)
        z = self.x[self.path_idx]
        z = z - z.mean(axis=1, keepdims=True)
        num = float(np.sum(z[:, 1:] * z[:, :-1])); den = float(np.sum(z[:, :-1] ** 2))
        self.a = float(min(max(num / max(den, 1e-12), 0.5), 0.9999))
        self.sd = float(min(max(z.std(), 0.05), 1.5))
        return self.path()

    def summary(self):
        return {"ar_coef_per_step": round(self.a, 5), "level_log_sd": round(self.sd, 3)}


class MMPPLevel:
    """8-state Markov-modulated level, free values (geometric mean fixed at 1; the daily profile carries the
    scale) and a free transition matrix (sampled transitions + 0.5 pseudo-counts on the diagonal-heavy prior)."""
    name = "mmpp"
    K = 8

    def __init__(self, nst):
        self.vals = np.exp(np.linspace(-1.4, 1.4, self.K))
        stay = 1.0 - DT / 1800.0
        self.P = np.full((self.K, self.K), (1.0 - stay) / (self.K - 1)); np.fill_diagonal(self.P, stay)
        self.init = np.full(self.K, 1.0 / self.K)
        self.path_idx = np.full((D, nst), self.K // 2, np.int64)

    def path(self):
        return self.vals[self.path_idx]

    def update(self, cnt, phi, sbin, rng):
        full = (np.zeros(self.K, np.int64), np.full(self.K, self.K - 1, np.int64))
        trans = ffbs_matrix(cnt, phi, sbin, self.vals, self.P, self.init, rng.uniform(size=cnt.shape),
                            self.path_idx, *full)
        prior = np.full((self.K, self.K), 0.5 / (self.K - 1)); np.fill_diagonal(prior, 20.0)
        T = trans + prior
        self.P = T / T.sum(1, keepdims=True)
        occ = np.bincount(self.path_idx.ravel(), minlength=self.K).astype(float) + 1.0
        self.init = occ / occ.sum()
        # free values: Poisson MLE per state from counts and exposure
        expo = np.zeros(self.K); hits = np.zeros(self.K)
        e = phi[:, sbin] * DT
        np.add.at(expo, self.path_idx.ravel(), e.ravel())
        np.add.at(hits, self.path_idx.ravel(), cnt.ravel())
        v = (hits + 0.5) / (expo + 0.5)              # half a pseudo-event at value 1: no empty state collapses
        self.vals = v / np.exp(np.mean(np.log(v)))
        return self.path()

    def summary(self):
        return {"mmpp_values": self.vals.round(3).tolist(), "mmpp_stay": np.diag(self.P).round(4).tolist()}


def fit(data_dir, level):
    if level == "ar":
        est, diag = rc.fit(data_dir, sweeps=320, seed=23, level_model=ARLevel)
    else:
        est, diag = rc.fit(data_dir, sweeps=360, seed=11, level_model=MMPPLevel, count_fractions=True)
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
