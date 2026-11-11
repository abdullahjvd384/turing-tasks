"""Correct alternative `ar_level` of #392708 (run LIVE by the real verifier; README, Verification).

The hidden activity level of each instrument is a log-AR(1) process on a 41-point log grid per 60-s step
(x_{s+1} = rho x_s + sqrt(1 - rho^2) sigma e_s, discretised to the grid; transitions of more than 6 grid steps,
beyond 5 innovation standard deviations per step, are dropped),
a gradual-drift model instead of the reference's keep-or-redraw jumps; rho is kept at or above the one-step value
of the stated correlation bound (1 - 60/1200), and rho and sigma are re-estimated from the sampled path in every
sweep. The path is drawn by forward filtering / backward sampling. Everything else is the shared loop of altcore.py
(the reference's role sampler and M-steps; the impact exponent on a fixed grid); 300 sweeps from seed 2.

usage: python ar_level_variant.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import altcore  # noqa: E402

GRID = 41
BAND = 6              # transitions beyond 6 grid steps (> 5 innovation SDs per 60 s) are dropped
LOGS = np.linspace(-3.0, 3.0, GRID)


@njit(cache=False)
def ffbs_full(n_exo, prof_step, lev, P, pi0, unif, out):
    D, ns = n_exo.shape
    G = lev.shape[0]
    lg = np.log(lev)
    fw = np.empty((ns, G))
    for i in range(D):
        for s in range(ns):
            best = -1e300
            for q in range(G):
                x = n_exo[i, s] * lg[q] - lev[q] * prof_step[i, s]
                fw[s, q] = x
                if x > best:
                    best = x
            for q in range(G):
                fw[s, q] = np.exp(fw[s, q] - best)
        z = 0.0
        for q in range(G):
            fw[0, q] *= pi0[q]
            z += fw[0, q]
        for q in range(G):
            fw[0, q] /= z
        for s in range(1, ns):
            z = 0.0
            for q in range(G):
                acc = 0.0
                for r in range(max(0, q - BAND), min(G, q + BAND + 1)):
                    acc += fw[s - 1, r] * P[r, q]
                fw[s, q] *= acc
                z += fw[s, q]
            for q in range(G):
                fw[s, q] /= z
        u = unif[i, ns - 1]
        acc = 0.0
        cur = G - 1
        for q in range(G):
            acc += fw[ns - 1, q]
            if u <= acc:
                cur = q
                break
        out[i, ns - 1] = cur
        wq = np.empty(G)
        for s in range(ns - 2, -1, -1):
            z = 0.0
            for q in range(G):
                wq[q] = fw[s, q] * P[q, cur] if abs(q - cur) <= BAND else 0.0
                z += wq[q]
            u = unif[i, s] * z
            acc = 0.0
            nxt = G - 1
            for q in range(G):
                acc += wq[q]
                if u <= acc:
                    nxt = q
                    break
            cur = nxt
            out[i, s] = cur


class ARLevel:
    def __init__(self):
        self.rho = np.exp(-60.0 / 1800.0)
        self.sd = 0.5

    def init(self, shape):
        self.li = np.zeros(shape, np.int64)

    def _matrices(self):
        innov = self.sd * np.sqrt(1.0 - self.rho ** 2)
        P = np.exp(-0.5 * ((LOGS[None, :] - self.rho * LOGS[:, None]) / innov) ** 2)
        idx = np.arange(GRID)
        P[np.abs(idx[:, None] - idx[None, :]) > BAND] = 0.0
        P /= P.sum(1, keepdims=True)
        pi0 = np.exp(-0.5 * (LOGS / self.sd) ** 2)
        return P, pi0 / pi0.sum()

    def sample(self, n_exo, prof_step, rng):
        P, pi0 = self._matrices()
        lev = np.exp(LOGS)
        ffbs_full(n_exo, prof_step, lev, P, pi0, rng.uniform(size=n_exo.shape), self.li)
        return lev, self.li

    def update(self):
        x = LOGS[self.li]
        x = x - x.mean(1, keepdims=True)
        sd = float(np.sqrt((x ** 2).mean()))
        r = float((x[:, 1:] * x[:, :-1]).sum() / max((x[:, :-1] ** 2).sum(), 1e-12))
        self.sd = min(max(sd, 0.05), 1.5)
        self.rho = min(max(r, 1.0 - 60.0 / 1200.0), 0.9999)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    res = altcore.fit(a.data_dir, ARLevel(), sweeps=300, seed=2)
    with open(a.output, "w") as fh:
        json.dump(res, fh, indent=1)
