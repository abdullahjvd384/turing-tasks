"""Correct alternative 1 for salience-latency-cascades (task 393445): continuous-salience comparator.

Same stated model as the reference (solution/estimate.py) and the same cause sweep (imported), but an
independent treatment of the two parts that carry the crux:
  * salience: a CONTINUOUS value per call (not a grid), updated by a zero-or-positive choice (exact, the
    positive part integrated by quadrature) followed by random-walk Metropolis steps on ln(nu);
  * salience law: an atom at 0 plus a piecewise-constant density of ln(nu) on 32 bins over [ln 0.02, ln 10],
    re-estimated each sweep from the sampled saliences (stochastic EM), instead of a grid EM step;
  * delay parameters: coordinate ascent, (c_j, gamma_j) per species for fixed beta, then beta by a bounded
    one-dimensional search, instead of one joint L-BFGS fit.
Shared with the reference: the stated model, the cause sweep and its burst model (Janossy ratios), the
hourly spontaneous rates, the reply-count M-step. Estimates average the second half of the sweeps.

usage: python3 comparator.py --data-dir DIR --output FILE.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize, minimize_scalar

# the reference (estimate.py): next to this file (staged deliverable), in solution/ (shipped copy in
# solution/evidence/) or in tasks/task-393445/solution (development copy in dev/task-393445/alt/)
_here = Path(__file__).resolve()
for _d in (_here.parent, _here.parents[1], _here.parents[3] / "tasks" / "task-393445" / "solution"):
    if (_d / "estimate.py").exists() and _d / "estimate.py" != _here:
        sys.path.insert(0, str(_d))
        break
import estimate as ref  # noqa: E402

NS, HORIZON, HOURS, NB, HBINS, BURST_W = ref.NS, ref.HORIZON, ref.HOURS, ref.NB, ref.HBINS, ref.BURST_W
MIN_LAT, SPAN = ref.MIN_LAT, ref.SPAN
NBIN = 32
LO, HI = math.log(0.02), math.log(10.0)
EDGES = np.linspace(LO, HI, NBIN + 1)
BW = (HI - LO) / NBIN
SWEEPS = 500
TIME_LIMIT = 540.0
MH_STEPS = 4
QUAD = 8                     # quadrature points per bin for the zero-or-positive choice


@njit(cache=False)
def _child_loglik(x, l, t, kid_ptr, kid_idx, c, g, beta):
    """sum over the replies of call l of ln g(delay | nu = e^x), plus nk * x (the nu^nk factor)."""
    a = c * math.exp(-beta * x)
    z = 1.0 - (1.0 + SPAN / a) ** (-g)
    nk = kid_ptr[l + 1] - kid_ptr[l]
    s = nk * (x + math.log(g / a / z))
    for r in range(kid_ptr[l], kid_ptr[l + 1]):
        s -= (1.0 + g) * math.log1p((t[kid_idx[r]] - t[l] - MIN_LAT) / a)
    return s


@njit(cache=False)
def _exposure(x, tail, c, g, beta):
    s = tail - MIN_LAT
    if s >= SPAN:
        return 1.0
    if s <= 0.0:
        return 0.0
    a = c * math.exp(-beta * x)
    z = 1.0 - (1.0 + SPAN / a) ** (-g)
    return (1.0 - (1.0 + s / a) ** (-g)) / z


@njit(cache=False)
def update_salience(t, sp, tail, cs, gs, beta, colsum, p0, logd, kid_ptr, kid_idx, lnu, iszero,
                    u1, u2, nrm, uacc):
    """lnu: ln(nu) of positive saliences; iszero: nu == 0. logd[b]: log density of ln(nu) in bin b
    (given nu > 0). Exposure of every call: E[nu G] accumulated by the caller from the new state."""
    n = t.shape[0]
    # marginal likelihood of 'no reply' for nu > 0, per species (complete window), by quadrature
    zpos = np.zeros(NS)
    for j in range(NS):
        s = 0.0
        for b in range(NBIN):
            for q in range(QUAD):
                x = LO + (b + (q + 0.5) / QUAD) * BW
                s += math.exp(logd[b]) * (BW / QUAD) * math.exp(-math.exp(x) * colsum[j])
        zpos[j] = s
    for l in range(n):
        j = sp[l]
        nk = kid_ptr[l + 1] - kid_ptr[l]
        if nk == 0:
            pz = p0 / (p0 + (1.0 - p0) * zpos[j])
            if u1[l] < pz:
                iszero[l] = True
                continue
            if iszero[l]:              # leave zero: draw ln(nu) from the no-reply posterior by bins
                tot = 0.0
                for b in range(NBIN):
                    tot += math.exp(logd[b] - math.exp(LO + (b + 0.5) * BW) * colsum[j])
                x = u2[l] * tot
                acc = 0.0
                bb = NBIN - 1
                for b in range(NBIN):
                    acc += math.exp(logd[b] - math.exp(LO + (b + 0.5) * BW) * colsum[j])
                    if x <= acc:
                        bb = b
                        break
                lnu[l] = LO + (bb + 0.5) * BW
                iszero[l] = False
        elif iszero[l]:
            iszero[l] = False
            lnu[l] = 0.0
        # random-walk Metropolis on ln(nu) given the replies and the exposure
        x = lnu[l]
        b = min(max(int((x - LO) / BW), 0), NBIN - 1)
        cur = logd[b] + _child_loglik(x, l, t, kid_ptr, kid_idx, cs[j], gs[j], beta) \
            - math.exp(x) * colsum[j] * _exposure(x, tail[l], cs[j], gs[j], beta)
        for m in range(MH_STEPS):
            y = x + 0.6 * nrm[l, m]
            if y < LO or y >= HI:
                continue
            b = int((y - LO) / BW)
            new = logd[b] + _child_loglik(y, l, t, kid_ptr, kid_idx, cs[j], gs[j], beta) \
                - math.exp(y) * colsum[j] * _exposure(y, tail[l], cs[j], gs[j], beta)
            if math.log(uacc[l, m]) < new - cur:
                x = y
                cur = new
        lnu[l] = x


@njit(cache=False)
def species_nll(x, lag, lognu, beta):
    c = math.exp(x[0]); g = math.exp(x[1])
    s = 0.0
    for r in range(lag.shape[0]):
        a = c * math.exp(-beta * lognu[r])
        z = 1.0 - (1.0 + SPAN / a) ** (-g)
        s -= math.log(g / a / z) - (1.0 + g) * math.log1p(lag[r] / a)
    return s


def fit_delays(lag, jsrc, lognu, cs, gs, beta):
    for j in range(NS):
        sel = jsrc == j
        if sel.sum() < 5:
            continue
        res = minimize(species_nll, np.log([cs[j], gs[j]]), args=(lag[sel], lognu[sel], beta), method="L-BFGS-B",
                       bounds=[(math.log(ref.C_BOUNDS[0]), math.log(ref.C_BOUNDS[1])),
                               (math.log(ref.G_BOUNDS[0]), math.log(ref.G_BOUNDS[1]))], options={"maxiter": 20})
        cs[j], gs[j] = np.exp(res.x)

    def total(b):
        return sum(species_nll(np.log([cs[j], gs[j]]), lag[jsrc == j], lognu[jsrc == j], b) for j in range(NS))
    beta = float(minimize_scalar(total, bounds=ref.B_BOUNDS, method="bounded", options={"xatol": 1e-3}).x)
    return cs, gs, beta


def law_moments(p0, w):
    """E[nu], E[nu^2] of the atom-plus-log-histogram law (exact within bins)."""
    lo, hi = EDGES[:-1], EDGES[1:]
    m1 = (np.exp(hi) - np.exp(lo)) / BW
    m2 = (np.exp(2 * hi) - np.exp(2 * lo)) / (2 * BW)
    return (1 - p0) * float(w @ m1), (1 - p0) * float(w @ m2)


def run(data_dir, seed=1, sweeps=SWEEPS):
    clock = time.time()
    rng = np.random.default_rng(seed)
    calls = pd.read_csv(os.path.join(data_dir, "calls.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    o = np.argsort(calls["time"].to_numpy(float), kind="stable")
    t = calls["time"].to_numpy(float)[o]; sp = calls["species"].to_numpy(np.int64)[o]
    n = t.shape[0]
    hour = ((t % 86400.0) // 3600.0).astype(np.int64) % HOURS
    hexp = ref.hour_exposure(t0, t1)
    tail = t1 - t
    first = ref.window_starts(t)
    phi = np.repeat((np.bincount(sp, minlength=NS) / (t1 - t0))[:, None], HOURS, 1) * 0.6
    A = np.full((NS, NS), 0.1); cs = np.full(NS, 6.0); gs = np.ones(NS); beta = 0.25
    pb = np.r_[0.7, np.full(NB, 0.3 / NB)]; qb = np.full((NS, NS), 1.0 / NS); hb = np.full(HBINS, 1.0 / HBINS)
    p0 = 0.3; w = np.full(NBIN, 1.0 / NBIN)
    cause = np.zeros(n, np.int64); src = np.full(n, -1, np.int64)
    nburst = np.zeros(n, np.int64); nrep = np.zeros(n, np.int64)
    lnu = np.zeros(n); iszero = np.zeros(n, np.bool_)
    hw = BURST_W / HBINS
    hist = []
    for sw in range(sweeps):
        nu = np.where(iszero, 0.0, np.exp(lnu))
        ref.sweep_causes(t, sp, hour, first, phi, A, cs, gs, beta, pb, qb, hb, nu, cause, src, nburst, nrep,
                         rng.uniform(size=n))
        rep = np.nonzero(cause == 2)[0]
        kid_idx = rep[np.argsort(src[rep], kind="stable")]
        kid_ptr = np.r_[0, np.cumsum(np.bincount(src[rep], minlength=n))].astype(np.int64)
        logd = np.log(np.maximum(w, 1e-300) / BW)
        update_salience(t, sp, tail, cs, gs, beta, A.sum(0), p0, logd, kid_ptr, kid_idx, lnu, iszero,
                        rng.uniform(size=n), rng.uniform(size=n), rng.normal(size=(n, MH_STEPS)),
                        rng.uniform(size=(n, MH_STEPS)))
        nu = np.where(iszero, 0.0, np.exp(lnu))
        # ---- M-step
        p0 = float(iszero.mean())
        pos = lnu[~iszero]
        cnt_b = np.bincount(np.clip(((pos - LO) / BW).astype(np.int64), 0, NBIN - 1), minlength=NBIN) + 0.1
        w = cnt_b / cnt_b.sum()
        G = np.ones(n)
        late = np.nonzero((tail < HORIZON) & ~iszero)[0]
        for l in late:
            G[l] = ref.lomax_cdf(tail[l] - MIN_LAT, cs[sp[l]] * nu[l] ** (-beta), gs[sp[l]])
        cnt = np.zeros((NS, NS)); np.add.at(cnt, (sp[rep], sp[src[rep]]), 1.0)
        A = cnt / np.maximum(np.bincount(sp, weights=nu * G, minlength=NS), 1e-12)[None, :]
        cs, gs, beta = fit_delays(t[rep] - t[src[rep]] - MIN_LAT, sp[src[rep]], lnu[src[rep]], cs, gs, beta)
        heads = cause == 0
        num = np.zeros((NS, HOURS)); np.add.at(num, (sp[heads], hour[heads]), 1.0)
        phi = np.maximum(num / np.maximum(hexp, 1.0)[None, :], 1e-12)
        sizes = np.bincount(np.minimum(nburst[heads], NB), minlength=NB + 1).astype(float) + 0.5
        pb = sizes / sizes.sum()
        mem = np.nonzero(cause == 1)[0]
        qc = np.full((NS, NS), 0.5); np.add.at(qc, (sp[src[mem]], sp[mem]), 1.0)
        qb = qc / qc.sum(1, keepdims=True)
        hc = np.bincount(np.minimum(((t[mem] - t[src[mem]]) / hw).astype(np.int64), HBINS - 1),
                         minlength=HBINS).astype(float) + 0.5
        hb = hc / hc.sum()
        m1, m2 = law_moments(p0, w)
        hist.append((A * m1, m2 / m1 ** 2 - 1.0, beta))
        if time.time() - clock > TIME_LIMIT and sw >= 79:
            break
    keep = hist[len(hist) // 2:]
    return {"A": sum(h[0] for h in keep) / len(keep), "V": float(np.mean([h[1] for h in keep])),
            "beta": float(np.mean([h[2] for h in keep])), "sweeps": len(hist), "c": cs.tolist(),
            "gamma": gs.tolist(), "seconds": time.time() - clock}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    fit = run(args.data_dir)
    A = np.where(fit["A"] < 1e-4, 0.0, fit["A"])
    out = {"response_matrix": [[round(float(v), 6) for v in row] for row in A],
           "salience_variance": round(max(fit["V"], 0.0), 6),
           "latency_exponent": round(min(max(fit["beta"], 0.0), 0.5), 6)}
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
