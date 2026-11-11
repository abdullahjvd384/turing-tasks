"""Unit test of the reference's Gibbs full conditional (solution/estimate.py, gibbs_sweep) against brute force.

For random trades of a 12-hour slice of development dataset 1, in states reached by sweeps of the sampler from the
all-exogenous start (fixed plausible parameters), the sampler's candidate log-weights are compared with differences
of the full complete-data log-likelihood computed from scratch for each candidate configuration: Cox terms of the
exogenous primaries, log evoked rates of the evoked primaries (live parents only), the compensator of every trade
with its exposure up to the end of its liveness, and the Janossy burst terms. Any infeasible candidate (an evoked
primary left without a live parent) must be infeasible in both.

usage: python gibbs_unit_test.py [ESTIMATE_PY] [DATA_DIR]   (prints the worst absolute difference per state)
"""
import importlib.util
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
est_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "estimate.py")
data_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "..", "environment", "data", "dataset_1")
spec = importlib.util.spec_from_file_location("ref_est", est_path)
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)

TCUT = 12 * 3600.0
tr = pd.read_csv(os.path.join(data_dir, "trades.csv"))
tr = tr[tr.time < TCUT]
t = tr["time"].to_numpy(float); c = tr["instrument"].to_numpy(np.int64)
N = t.size; T = TCUT
rng = np.random.default_rng(7)
B = np.array([[.25, .05, .04], [.06, .22, .05], [.04, .07, .24]])
cp = np.array([6.0, 9.0, 4.0]); gp = np.array([.55, .6, .7])
mu = rng.uniform(0.001, 0.004, N)
pn = np.r_[0.7, 0.3 * 0.6 ** np.arange(R.NMAX)]; pn /= pn.sum()
mix = np.array([[.7, .2, .1], [.15, .7, .15], [.1, .2, .7]]); hb = rng.dirichlet(np.ones(R.HB))
ptr, src = R.build_pairs(t); prv, nxt = R.same_inst_links(c)
role = np.zeros(N, np.int64); lead = np.full(N, -1, np.int64); nleg = np.zeros(N, np.int64)
dec = np.arange(N, dtype=np.int64)
colB = B.sum(0)
hw = 2.0 / R.HB


def full_ll(role, lead, nleg, dec):
    S = np.zeros(N); lam = np.zeros(N)
    R.recompute_S(t, c, dec, nxt, R.MODE_FULL, S)
    R.recompute_lam(t, c, ptr, src, S, B, cp, gp, lam)
    ll = 0.0
    for k in range(N):
        if role[k] == 0:
            ll += math.log(mu[k])
        elif role[k] == 1:
            if lam[k] <= 0:
                return -np.inf
            ll += math.log(lam[k])
        else:
            b = min(int((t[k] - t[lead[k]]) / hw), R.HB - 1)
            ll += math.log(mix[c[lead[k]], c[k]] * hb[b] / hw)
        if role[k] != 2:
            ll += math.log(pn[nleg[k]]) + math.lgamma(nleg[k] + 1)
        ll -= colB[c[k]] * R.kcdf(min(S[k], T) - t[k], cp[c[k]], gp[c[k]])
    return ll


def state_arrays():
    S = np.zeros(N); lam = np.zeros(N)
    R.recompute_S(t, c, dec, nxt, R.MODE_FULL, S)
    R.recompute_lam(t, c, ptr, src, S, B, cp, gp, lam)
    return S, lam


def check(tag, ntest=200):
    S, lam = state_arrays()
    worst = 0.0; tested = 0; mism = 0
    for k in rng.choice(N, min(ntest, N), replace=False):
        pout = np.zeros((64, 3))
        nc = R.gibbs_sweep(t, c, T, ptr, src, prv, nxt, R.MODE_FULL, role, lead, nleg, dec, S, lam,
                           mu, B, cp, gp, pn, mix, hb, np.zeros(N), np.zeros(N), int(k), pout)
        if nc < 2:
            continue
        lls = []
        for r in range(nc):
            ro, ld = int(pout[r, 0]), int(pout[r, 1])
            r2, l2, n2, d2 = role.copy(), lead.copy(), nleg.copy(), dec.copy()
            if r2[k] == 2:
                n2[l2[k]] -= 1
            r2[k] = ro; l2[k] = ld; d2[k] = ld if ro == 2 else k
            if ro == 2:
                n2[ld] += 1
            lls.append(full_ll(r2, l2, n2, d2))
        lls = np.array(lls); lw = pout[:nc, 2]
        feas_b = np.isfinite(lls); feas_g = lw > -1e29
        mism += int((feas_b != feas_g).sum())
        ok = feas_b & feas_g
        if ok.sum() >= 2:
            d1 = lls[ok] - lls[ok][0]; d2 = lw[ok] - lw[ok][0]
            worst = max(worst, float(np.abs(d1 - d2).max())); tested += 1
    print(f"{tag}: trades tested {tested}, feasibility mismatches {mism}, worst |difference| {worst:.3e}")
    return worst, mism


def sweep():
    S, lam = state_arrays()
    R.gibbs_sweep(t, c, T, ptr, src, prv, nxt, R.MODE_FULL, role, lead, nleg, dec, S, lam, mu, B, cp, gp, pn, mix,
                  hb, rng.uniform(size=N), np.zeros(N), -1, np.zeros((64, 3)))


print(f"slice: {N} trades of {os.path.basename(os.path.normpath(data_dir))} (development data) before {TCUT:.0f} s")
res = [check("all-exogenous start")]
for s in range(1, 6):
    sweep()
    if s in (1, 5):
        res.append(check(f"after {s} sweep(s): legs {np.mean(role == 2):.3f}, evoked {np.mean(role == 1):.3f}"))
ok = all(w < 1e-8 and m == 0 for w, m in res)
print("RESULT:", "PASS" if ok else "FAIL")
