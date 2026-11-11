"""Unit test of the Gibbs full conditional in ref.py against brute-force complete-data log-likelihoods."""
import json
import math
import sys

import numpy as np

sys.path.insert(0, ".")
import ref as R  # noqa: E402

data = sys.argv[1] if len(sys.argv) > 1 else "data/b1"
TCUT = float(sys.argv[2]) if len(sys.argv) > 2 else 4 * 3600.0
z = np.load(f"{data}/latent.npz")
tr = json.load(open(f"{data}/truth.json"))
t_all = np.round(z["t"], 3)
o = np.lexsort((z["inst"], t_all))
sel = t_all[o] < TCUT
t = t_all[o][sel]; c = z["inst"][o][sel].astype(np.int64)
zdec = z["dec"][o][sel]; zleg = z["leg"][o][sel]; zkind = z["kind"][o][sel]
N = t.size; T = TCUT
B = np.asarray(tr["decision_matrix"], float); cp = np.asarray(tr["kernel"]["c"], float)
gp = np.asarray(tr["kernel"]["gamma"], float)
rng = np.random.default_rng(1)
mu = rng.uniform(0.001, 0.004, N)
pn = np.r_[0.7, 0.3 * 0.6 ** np.arange(R.NMAX)]; pn /= pn.sum()
mix = np.array([[.7, .2, .1], [.15, .7, .15], [.1, .2, .7]]); hb = np.full(R.HB, 1.0 / R.HB)
ptr, src = R.build_pairs(t); prv, nxt = R.same_inst_links(c)
role = np.zeros(N, np.int64); lead = np.full(N, -1, np.int64); nleg = np.zeros(N, np.int64)
dec = np.arange(N, dtype=np.int64)
first = {}
for k in range(N):
    if not zleg[k]:
        first[int(zdec[k])] = k
for k in range(N):
    if zleg[k] and int(zdec[k]) in first:
        p = first[int(zdec[k])]; role[k] = 2; lead[k] = p; dec[k] = p; nleg[p] += 1
    else:
        role[k] = 0 if zkind[k] == 0 else 1
colB = B.sum(0)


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
            b = min(int((t[k] - t[lead[k]]) / (2.0 / R.HB)), R.HB - 1)
            ll += math.log(mix[c[lead[k]], c[k]] * hb[b] / (2.0 / R.HB))
        if role[k] != 2:
            ll += math.log(pn[nleg[k]]) + math.lgamma(nleg[k] + 1)
        ll -= colB[c[k]] * R.kcdf(min(S[k], T) - t[k], cp[c[k]], gp[c[k]])
    return ll


def run_state(tag):
    S = np.zeros(N); lam = np.zeros(N)
    R.recompute_S(t, c, dec, nxt, R.MODE_FULL, S)
    R.recompute_lam(t, c, ptr, src, S, B, cp, gp, lam)
    worst = 0.0; ntest = 0
    ks = rng.choice(N, min(200, N), replace=False)
    for k in ks:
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
        ok = np.isfinite(lls) & (lw > -1e29)
        if (np.isfinite(lls) != (lw > -1e29)).any():
            print(tag, "feasibility mismatch at", k, lls, lw)
        if ok.sum() >= 2:
            d1 = lls[ok] - lls[ok][0]; d2 = lw[ok] - lw[ok][0]
            err = np.abs(d1 - d2).max(); worst = max(worst, err); ntest += 1
            if err > 1e-6:
                print(tag, "k", k, "roles", pout[:nc, 0], "brute", np.round(d1, 4), "gibbs", np.round(d2, 4))
    print(tag, "tested", ntest, "worst abs diff", worst)


run_state("truth-state")
# a perturbed state: one plain sweep of the sampler from the truth state with random uniforms
S = np.zeros(N); lam = np.zeros(N)
R.recompute_S(t, c, dec, nxt, R.MODE_FULL, S); R.recompute_lam(t, c, ptr, src, S, B, cp, gp, lam)
R.gibbs_sweep(t, c, T, ptr, src, prv, nxt, R.MODE_FULL, role, lead, nleg, dec, S, lam, mu, B, cp, gp, pn, mix, hb,
              rng.uniform(size=N), np.zeros(N), -1, np.zeros((64, 3)))
run_state("after-sweep")
