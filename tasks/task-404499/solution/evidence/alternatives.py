"""Two correct alternatives to the reference (run LIVE in the verifier, never replayed).

Both use the reference's role sampler (ref_core.py, a byte-identical copy of solution/estimate.py: the five roles,
the pools and timeout intensities, the Janossy burst factors) and differ from it in everything else:

  alt_a  level: log-AR(1) with refresh jumps on the 41-point grid (per 60-s step a local Gaussian AR move within 8
         grid cells or, with probability p, a fresh log-normal value; a, the innovation sd, p and the refresh sd by
         stochastic EM), patience hazard on 16 age bins (edges 0-5000 s), release delays on 20 log bins, 320 sweeps,
         seed 23.
  alt_b  level: free 8-state Markov-modulated rate (free state values and a free transition matrix with a
         persistence pseudo-count, Baum-Welch-type counts from the sampled path), patience hazard on 7 coarse
         age bins, release delays on 8 log bins, fractions COUNTED from the sampled roles (not role
         probabilities), 360 sweeps, seed 11.

usage: python alternatives.py a|b --data-dir DIR --output FILE; in the verifier (run_controls.py) the estimator
directory holds estimate.py (a wrapper calling alternatives.main("a" | "b")), alternatives.py and ref_core.py.
"""
import argparse
import json
import os
import sys

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_core as R  # noqa: E402

ALT = "a"
GRIDS = {
    "a": dict(AEDGE=np.array([0.0, 10, 20, 40, 60, 90, 130, 180, 250, 350, 500, 700, 1000, 1500, 2500, 5000, 1e12]),
              REDGE=np.exp(np.linspace(np.log(R.REL_LO - 0.001), np.log(R.REL_HI + 0.001), 21))),
    "b": dict(AEDGE=np.array([0.0, 30, 90, 240, 600, 1500, 4000, 1e12]),
              REDGE=np.exp(np.linspace(np.log(R.REL_LO - 0.001), np.log(R.REL_HI + 0.001), 9))),
}


def set_grids(which):
    """Must run before the first call of any compiled kernel (numba freezes module globals at compilation)."""
    g = GRIDS[which]
    R.AEDGE = g["AEDGE"]; R.NA = R.AEDGE.size - 1
    R.REDGE = g["REDGE"]; R.RB = R.REDGE.size - 1


@njit(cache=False)
def ffbs_matrix(cnt, phicell, vals, K, pi0, u, idx, trans, band):
    """FFBS for a finite-state level with transition matrix K; returns sampled indices in idx and adds the
    sampled transition counts to trans. K is used only within |g - h| <= band (the AR kernel is negligible beyond)."""
    nI, nc = cnt.shape
    S = vals.size
    lv = np.log(vals)
    al = np.empty((nc, S))
    for i in range(nI):
        for s in range(nc):
            mx = -1e300
            for g in range(S):
                v = cnt[i, s] * lv[g] - vals[g] * phicell[i, s] * R.DT
                al[s, g] = v
                if v > mx:
                    mx = v
            for g in range(S):
                al[s, g] = np.exp(al[s, g] - mx)
        z = 0.0
        for g in range(S):
            al[0, g] *= pi0[g]; z += al[0, g]
        for g in range(S):
            al[0, g] /= z
        for s in range(1, nc):
            z = 0.0
            for g in range(S):
                w = 0.0
                for h in range(max(0, g - band), min(S, g + band + 1)):
                    w += al[s - 1, h] * K[h, g]
                al[s, g] *= w; z += al[s, g]
            for g in range(S):
                al[s, g] /= z
        x = u[i, nc - 1] * 1.0; acc = 0.0; cur = S - 1
        for g in range(S):
            acc += al[nc - 1, g]
            if x <= acc:
                cur = g; break
        idx[i, nc - 1] = cur
        for s in range(nc - 2, -1, -1):
            z = 0.0
            g0 = max(0, cur - band); g1 = min(S, cur + band + 1)
            for g in range(g0, g1):
                z += al[s, g] * K[g, cur]
            x = u[i, s] * z; acc = 0.0; nx = g1 - 1
            for g in range(g0, g1):
                acc += al[s, g] * K[g, cur]
                if x <= acc:
                    nx = g; break
            trans[nx, cur] += 1.0
            cur = nx
            idx[i, s] = cur


@njit(cache=False)
def ffbs_arj(cnt, phicell, vals, K, band, p, prior, u, uj, idx, out):
    """FFBS for the AR(1)-with-refresh level: per step, with probability 1 - p a local AR move (K, used within
    |g - h| <= band), with probability p a fresh value from prior. The backward pass also samples whether each
    transition was a refresh. out: [refreshes, sum log^2 at refreshes, n refreshes, sum x0 x1, sum x0^2, sum x1^2,
    n AR moves] (stochastic-EM sufficient statistics)."""
    nI, nc = cnt.shape
    S = vals.size
    lv = np.log(vals)
    al = np.empty((nc, S))
    for i in range(nI):
        for s in range(nc):
            mx = -1e300
            for g in range(S):
                v = cnt[i, s] * lv[g] - vals[g] * phicell[i, s] * R.DT
                al[s, g] = v
                if v > mx:
                    mx = v
            for g in range(S):
                al[s, g] = np.exp(al[s, g] - mx)
        z = 0.0
        for g in range(S):
            al[0, g] *= prior[g]; z += al[0, g]
        for g in range(S):
            al[0, g] /= z
        for s in range(1, nc):
            z = 0.0
            for g in range(S):
                w = 0.0
                for h in range(max(0, g - band), min(S, g + band + 1)):
                    w += al[s - 1, h] * K[h, g]
                al[s, g] *= (1.0 - p) * w + p * prior[g]; z += al[s, g]
            for g in range(S):
                al[s, g] /= z
        x = u[i, nc - 1]; acc = 0.0; cur = S - 1
        for g in range(S):
            acc += al[nc - 1, g]
            if x <= acc:
                cur = g; break
        idx[i, nc - 1] = cur
        for s in range(nc - 2, -1, -1):
            z = 0.0
            for g in range(S):
                kk = K[g, cur] if abs(g - cur) <= band else 0.0
                z += al[s, g] * ((1.0 - p) * kk + p * prior[cur])
            x = u[i, s] * z; acc = 0.0; nx = S - 1
            for g in range(S):
                kk = K[g, cur] if abs(g - cur) <= band else 0.0
                acc += al[s, g] * ((1.0 - p) * kk + p * prior[cur])
                if x <= acc:
                    nx = g; break
            kk = K[nx, cur] if abs(nx - cur) <= band else 0.0
            pj = p * prior[cur] / ((1.0 - p) * kk + p * prior[cur])
            if uj[i, s] < pj:
                out[0] += 1.0; out[1] += lv[cur] ** 2; out[2] += 1.0
            else:
                out[3] += lv[nx] * lv[cur]; out[4] += lv[nx] ** 2; out[5] += lv[cur] ** 2; out[6] += 1.0
            cur = nx
            idx[i, s] = cur
        out[1] += lv[idx[i, 0]] ** 2; out[2] += 1.0


class ARLevel:
    """log L on the 41-point grid: per 60-s step a local Gaussian AR(1) move (coefficient a, innovation sd e) or,
    with probability p, a refresh from a log-normal prior (log-sd s); all four by stochastic EM (refresh indicators
    sampled in the backward pass)."""

    def __init__(self, nc):
        self.g = np.linspace(-R.LOGR, R.LOGR, R.Q); self.vals = np.exp(self.g)
        self.a = 0.99; self.e = 0.08; self.p = 1 - np.exp(-R.DT / 1800.0); self.s = 0.5
        self.idx = np.full((R.D, nc), R.Q // 2, np.int64)

    def values(self):
        return self.vals[self.idx]

    def update(self, cntc, phicell, rng):
        K = np.exp(-0.5 * ((self.g[None, :] - self.a * self.g[:, None]) / self.e) ** 2)
        K *= np.abs(np.arange(R.Q)[None, :] - np.arange(R.Q)[:, None]) <= 8
        K /= K.sum(1, keepdims=True)
        prior = np.exp(-0.5 * (self.g / self.s) ** 2); prior /= prior.sum()
        out = np.zeros(7)
        nc = cntc.shape[1]
        ffbs_arj(cntc, phicell, self.vals, K, 8, self.p, prior, rng.uniform(size=(R.D, nc)),
                 rng.uniform(size=(R.D, nc)), self.idx, out)
        self.p = float(np.clip(out[0] / (R.D * (nc - 1)), 1e-6, 0.5))
        self.s = float(np.clip(np.sqrt(out[1] / max(out[2], 1.0)), 0.05, 1.5))
        if out[6] > 10:
            self.a = float(np.clip(out[3] / max(out[4], 1e-9), 0.5, 1.0))
            res = (out[5] - 2 * self.a * out[3] + self.a ** 2 * out[4]) / out[6]
            self.e = float(np.clip(np.sqrt(max(res, 0.0)), 0.03, 0.5))

    def diag(self):
        return dict(ar=round(self.a, 5), innov=round(self.e, 4), refresh_dwell=round(R.DT / self.p, 1), sd=round(self.s, 4))


class MMPPLevel:
    """Free 8-state Markov-modulated level: state values and transition matrix estimated from the sampled path."""
    S = 8

    def __init__(self, nc):
        self.vals = np.exp(np.linspace(-1.5, 1.5, self.S))
        self.K = np.full((self.S, self.S), 0.002 / (self.S - 1)); np.fill_diagonal(self.K, 0.998)
        self.idx = np.full((R.D, nc), self.S // 2, np.int64)

    def values(self):
        return self.vals[self.idx]

    def update(self, cntc, phicell, rng):
        pi0 = np.full(self.S, 1.0 / self.S)
        tr = np.zeros((self.S, self.S))
        ffbs_matrix(cntc, phicell, self.vals, self.K, pi0, rng.uniform(size=(R.D, cntc.shape[1])), self.idx, tr, self.S)
        num = np.bincount(self.idx.ravel(), weights=cntc.ravel(), minlength=self.S)
        den = np.bincount(self.idx.ravel(), weights=(phicell * R.DT).ravel(), minlength=self.S)
        v = np.where(den > 0, (num + 0.5) / (den + 0.5 / np.maximum(self.vals, 1e-6)), self.vals)
        o = np.argsort(v); v = v[o]
        occ = np.bincount(self.idx.ravel(), minlength=self.S)[o]
        v = v / np.exp((occ * np.log(v)).sum() / max(occ.sum(), 1))    # geometric mean 1 (the profile has the scale)
        tr = tr[np.ix_(o, o)] + np.eye(self.S) * 50.0 + 0.1                # persistence pseudo-count
        self.K = tr / tr.sum(1, keepdims=True)
        inv = np.empty(self.S, np.int64); inv[o] = np.arange(self.S)
        self.idx = inv[self.idx]
        self.vals = np.maximum(v, 1e-3)

    def diag(self):
        return dict(values=self.vals.round(3).tolist(), stay=np.diag(self.K).round(5).tolist())


def run(which, data_dir):
    set_grids(which)
    if which == "a":
        est, diag = R.fit(data_dir, sweeps=320, seed=23, level_cls=ARLevel)
    else:
        est, diag = R.fit(data_dir, sweeps=360, seed=11, level_cls=MMPPLevel, counted=True)
    return R.answer(est), diag


def main(which=None, argv=None):
    """CLI: --data-dir DIR --output FILE [--diag FILE]; which = "a" or "b" (default ALT, or a leading a / b)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("a", "b"):
        which = argv.pop(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--diag", default=None)
    a = ap.parse_args(argv)
    out, diag = run(which or ALT, a.data_dir)
    with open(a.output, "w") as fh:
        json.dump(out, fh, indent=1)
    if a.diag:
        with open(a.diag, "w") as fh:
            json.dump(diag, fh, indent=1)


if __name__ == "__main__":
    main()
