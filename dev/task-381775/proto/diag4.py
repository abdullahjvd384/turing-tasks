import sys
import numpy as np
from sem import *
import gen
d = np.load("data/p1_s11.npz"); sp = gen.SPECS["p1"]
rec, typ, tru = d["rec"], d["type"], d["true"]; T = float(d["T"])
ma = typ < 2
ta = rec[ma].astype(float); ka = typ[ma].astype(np.int64)
r = rec[~ma].astype(float); tt = tru[~ma].astype(float)
o = np.argsort(r, kind="stable"); r = r[o]; tt = tt[o]
st, en = stretches(ta)
j = np.searchsorted(en, r - 5e-4)
ok = (j < len(en)) & (np.abs(en[np.minimum(j, len(en) - 1)] - r) < 5e-4)
defer = ok; sa = np.where(ok, st[np.minimum(j, len(en) - 1)], 0.0)
wlo = np.where(defer, sa - DMAX, r - DMAX); whi = r.copy()
wmax = float(max((whi - wlo).max(), (r - tt).max())) + 1.0
A = np.asarray(sp["A"], float); c = np.asarray(sp["c"], float); g = np.asarray(sp["g"], float); mu = np.asarray(sp["m"], float)
ch = sp["chart"]; rng = np.random.default_rng(0); n = 400000
xs = np.where(rng.uniform(0, 1, n) < ch["w"], rng.uniform(0, ch["rt"], n), rng.uniform(ch["lo"], ch["hi"], n))
p = np.histogram(xs, EDGES)[0] / n
tau = tt.copy(); lam_a = np.zeros(len(ta)); lam_i = np.zeros(len(r))
all_lams(ta, ka, tau, r, wmax, mu, A, c, g, lam_a, lam_i)

def logpost(k, u):
    told = tau[k]
    ll = np.log(lam_at(u, k, ta, ka, tau, r, wmax, 2, mu, A, c, g))
    for q in range(np.searchsorted(ta, u), len(ta)):
        if ta[q] - u > L_CUT: break
        base = lam_a[q] - A[ka[q], 2] * kern(c[2], g[2], ta[q] - told)
        ll += np.log(base + A[ka[q], 2] * kern(c[2], g[2], ta[q] - u)) - np.log(lam_a[q])
    for q in range(np.searchsorted(r, u), np.searchsorted(r, u + L_CUT + wmax)):
        if q == k: continue
        if tau[q] > u and tau[q] - u <= L_CUT:
            base = lam_i[q] - A[2, 2] * kern(c[2], g[2], tau[q] - told)
            ll += np.log(base + A[2, 2] * kern(c[2], g[2], tau[q] - u)) - np.log(lam_i[q])
    ll -= A[:, 2].sum() * kcdf(c[2], g[2], T - u)
    ob = (dcdf(p, r[k] - u) - dcdf(p, sa[k] - u)) if defer[k] else dpdf(p, r[k] - u)
    return ll + np.log(ob + 1e-300)

# brute force posterior P(tau >= sa) for deferred entries, fine grid 0.01 s, vs truth indicator
idx = np.where(defer)[0][:300]
pin = []
for k in idx:
    grid = np.arange(wlo[k], whi[k], 0.01)
    lw = np.array([logpost(k, u) for u in grid])
    w = np.exp(lw - lw.max())
    pin.append(w[grid >= sa[k]].sum() / w.sum())
pin = np.array(pin)
print("deferred (first 300): posterior P(inside) mean %.3f   true share inside %.3f" % (pin.mean(), np.mean(tt[idx] >= sa[idx])))
