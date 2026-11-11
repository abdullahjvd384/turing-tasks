"""Correct alternative 2 for hawk-alarm-silence: a different model of the hidden flock level.

The reference models the flock level as a Markov jump process (keep or redraw at each 60-s step). This variant
models log M(t) as a stationary Gaussian AR(1) process on the same 300-s steps, sampled by forward filtering /
backward sampling with the FULL transition matrix between the points of a 37-point log grid (the reference's jump
process has a rank-one 'redraw' transition). Its persistence a = corr(log M(t), log M(t + 300 s)) and innovation scale
are estimated every sweep by regression on the sampled path, with a kept at or above exp(-300 / 600), the
persistence the stated correlation bound allows. Other differences: psi on 25 bins of 36 s, peak-frequency
histograms on 0.08-kHz bins, the start puts every call at or above 8.6 kHz in the seet class, seed 2.
Shared with the reference: the role sampler (latent cause of every call with the silence restart), the M-steps for
the profiles, the seet laws, psi and the response matrix (imported from solution/estimate.py).

usage: python3 ar_level_variant.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import os
import sys

import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))           # solution/ (or the deliverable's alt/ folder)
import estimate as E  # noqa: E402

E.PSI_EDGES = np.linspace(0.0, 900.0, 26)
E.FW = 0.08
E.NF = int(np.ceil((9.2 - E.F0) / E.FW))
E.NGRID = 37
A_MIN = float(np.exp(-E.STEP / E.LEVEL_TAU_MIN))
STATE = {"a": 0.97, "s": 0.6}


@njit(cache=False)
def ar_ffbs(stepk, counted, nsteps, expected, lg, trans, start, ru, state):
    nq = lg.shape[0]
    counts = np.zeros(nsteps)
    for k in range(stepk.shape[0]):
        if counted[k]:
            counts[stepk[k]] += 1.0
    grid = np.exp(lg)
    fw = np.zeros((nsteps, nq))
    for s in range(nsteps):
        top = -1e300
        for q in range(nq):
            fw[s, q] = counts[s] * lg[q] - grid[q] * expected[s]
            if fw[s, q] > top:
                top = fw[s, q]
        for q in range(nq):
            fw[s, q] = np.exp(fw[s, q] - top)
    z = 0.0
    for q in range(nq):
        fw[0, q] *= start[q]
        z += fw[0, q]
    for q in range(nq):
        fw[0, q] /= z
    pred = np.zeros(nq)
    for s in range(1, nsteps):
        for q2 in range(nq):
            acc = 0.0
            for q1 in range(nq):
                acc += fw[s - 1, q1] * trans[q1, q2]
            pred[q2] = acc
        z = 0.0
        for q in range(nq):
            fw[s, q] *= pred[q]
            z += fw[s, q]
        for q in range(nq):
            fw[s, q] /= z
    w = np.zeros(nq)
    acc = 0.0
    cur = nq - 1
    for q in range(nq):
        acc += fw[nsteps - 1, q]
        if ru[nsteps - 1] <= acc:
            cur = q
            break
    state[nsteps - 1] = cur
    for s in range(nsteps - 2, -1, -1):
        z = 0.0
        for q in range(nq):
            w[q] = fw[s, q] * trans[q, cur]
            z += w[q]
        acc = 0.0
        nxt = nq - 1
        for q in range(nq):
            acc += w[q] / z
            if ru[s] <= acc:
                nxt = q
                break
        cur = nxt
        state[s] = cur


def ar_path(stepk, counted, nsteps, expected, grid, prior, p_move, ru, rv, state):
    """Drop-in replacement for estimate.flock_path: AR(1) log-level; returns statistics that keep the
    reference's jump-process bookkeeping inert (its prior and p are not used here)."""
    lg = np.log(grid)
    a, s = STATE["a"], STATE["s"]
    mean = -0.5 * s * s
    sd_step = s * np.sqrt(max(1.0 - a * a, 1e-6))
    trans = np.exp(-0.5 * ((lg[None, :] - (mean + a * (lg[:, None] - mean))) / sd_step) ** 2)
    trans /= trans.sum(1, keepdims=True)
    start = np.exp(-0.5 * ((lg - mean) / s) ** 2)
    start /= start.sum()
    ar_ffbs(stepk, counted, nsteps, expected, lg, trans, start, ru, state)
    x = lg[state]
    x0, x1 = x[:-1] - x.mean(), x[1:] - x.mean()
    a_new = float(np.sum(x0 * x1) / max(np.sum(x0 * x0), 1e-12))
    STATE["a"] = min(max(a_new, A_MIN), 0.9999)
    STATE["s"] = float(max(np.std(x), 0.05))
    return 0.0, float(np.sum(x * x)), float(len(x))


E.flock_path = ar_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    out = E.estimate(a.data_dir, seed=2, start_khz=8.6)
    with open(a.output, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
