"""Third correct alternative (graded by the real verifier as the control `ar_level`; README, Verification).

The reference's latent cause structure and M-steps (imported from ../estimate.py), with a different model of
the activity level: log L_i follows a Gaussian AR(1) process (per 60-s step x' = phi x + e, e ~ N(0, s^2),
stationary start), i.e. gradual drift instead of the reference's keep-or-redraw jumps, on an 81-point log grid
(spacing 0.075; the 41-point grid of #393534's version, spacing 0.15, is as coarse as one step's innovation s and
biased the fit up by up to 0.04: dev/task-404444/evidence/main.jsonl, label `ar`). As in the reference, the level
scales the exogenous calls and the responses of its species (emissions: exogenous and response calls of each step;
exposure phi_i * DT + sum_j A[i, j] G_j[step]). The path is sampled by forward filtering / backward sampling with
the full grid transition matrix; phi and s are re-estimated from the sampled path each sweep, with phi held at or
above exp(-60 / 1200) so that the level respects the stated persistence bound. Everything else (labels, co-evoked
clusters, kernel, response matrix, profile) is the reference's.

usage: python ar_level_variant.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as R              # noqa: E402  the reference

PHI_MIN = float(np.exp(-60.0 / 1200.0))
STATE = {"phi": 0.98, "s": 0.1}


@njit(cache=False)
def _ffbs_ar(c, step, lab, phi_prof, sbin, nsteps, Lq, Ptr, pi0, u_pick, Lidx, A, G):
    D = 3
    Qn = Lq.shape[0]
    logL = np.log(Lq)
    cnt = np.zeros((D, nsteps))
    for k in range(c.shape[0]):
        if lab[k] != 1:
            cnt[c[k], step[k]] += 1.0
    al = np.zeros((nsteps, Qn))
    sxx = 0.0; sxy = 0.0; syy = 0.0; n = 0.0
    for i in range(D):
        for t in range(nsteps):
            Ph = phi_prof[i, sbin[t]] * 60.0
            for j in range(D):
                Ph += A[i, j] * G[j, t]
            mx = -1e300
            for q in range(Qn):
                v = cnt[i, t] * logL[q] - Lq[q] * Ph
                al[t, q] = v
                if v > mx:
                    mx = v
            for q in range(Qn):
                al[t, q] = np.exp(al[t, q] - mx)
        tot = 0.0
        for q in range(Qn):
            al[0, q] *= pi0[q]; tot += al[0, q]
        for q in range(Qn):
            al[0, q] /= tot
        for t in range(1, nsteps):
            tot = 0.0
            for q in range(Qn):
                v = 0.0
                for r in range(Qn):
                    v += al[t - 1, r] * Ptr[r, q]
                al[t, q] *= v; tot += al[t, q]
            for q in range(Qn):
                al[t, q] /= tot
        u = u_pick[i, nsteps - 1]; acc = 0.0; cur = Qn - 1
        for q in range(Qn):
            acc += al[nsteps - 1, q]
            if u <= acc:
                cur = q; break
        Lidx[i, nsteps - 1] = cur
        w = np.zeros(Qn)
        for t in range(nsteps - 2, -1, -1):
            tot = 0.0
            for q in range(Qn):
                w[q] = al[t, q] * Ptr[q, cur]; tot += w[q]
            u = u_pick[i, t] * tot; acc = 0.0; nq = Qn - 1
            for q in range(Qn):
                acc += w[q]
                if u <= acc:
                    nq = q; break
            x = logL[nq]; y = logL[cur]
            sxx += x * x; sxy += x * y; syy += y * y; n += 1.0
            cur = nq
            Lidx[i, t] = cur
    return sxx, sxy, syy, n


def ffbs_ar(c, step, lab, phi, sbin, nsteps, Lq, pri, p, u_jump, u_pick, Lidx, A, G):
    """Drop-in replacement for R.ffbs (same arguments; pri and p are not used)."""
    logL = np.log(Lq)
    a, s = STATE["phi"], STATE["s"]
    Ptr = np.exp(-0.5 * ((logL[None, :] - a * logL[:, None]) / s) ** 2)
    Ptr /= Ptr.sum(1, keepdims=True)
    sd0 = s / np.sqrt(max(1.0 - a * a, 1e-6))
    pi0 = np.exp(-0.5 * (logL / sd0) ** 2); pi0 /= pi0.sum()
    sxx, sxy, syy, n = _ffbs_ar(c, step, lab, phi, sbin, nsteps, Lq, Ptr, pi0, u_pick, Lidx, A, G)
    # centre: the profile carries the scale, so log L has mean 0 (as the reference's prior)
    a = min(max(sxy / max(sxx, 1e-12), PHI_MIN), 0.9999)
    s2 = max((syy - 2 * a * sxy + a * a * sxx) / max(n, 1.0), 1e-6)
    STATE["phi"], STATE["s"] = a, float(np.sqrt(max(s2, (0.5 * (Lq[1] / Lq[0] - 1)) ** 2)))
    return 0.0, 1e-6, 1.0                        # the reference's jump parameters are not used


def estimate(data_dir):
    R.Q = 81
    R.ffbs = ffbs_ar
    return R.estimate(data_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(estimate(a.data_dir), fh, indent=1)
