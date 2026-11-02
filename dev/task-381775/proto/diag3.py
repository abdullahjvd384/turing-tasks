import json, sys
import numpy as np
from sem import *
import gen
d = np.load(sys.argv[1]); sp = gen.SPECS[sys.argv[2]]; nrep = int(sys.argv[3]); fixtau = len(sys.argv) > 4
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
lab_a = np.zeros(len(ta), np.int64); lab_i = np.zeros(len(r), np.int64)
nev = len(ta) + len(r); lag_out = np.zeros(nev); lagtype = np.zeros(nev, np.int64); nlag = np.zeros(1, np.int64)
print("true deferral rule check: share deferred", defer.mean(), " true tau in window", np.mean((tt >= wlo - 1e-6) & (tt <= whi + 1e-6)))
for rep in range(nrep):
    all_lams(ta, ka, tau, r, wmax, mu, A, c, g, lam_a, lam_i)
    if not fixtau:
        move_taus(ta, ka, tau, r, wlo, whi, defer, sa, wmax, T, mu, A, c, g, p, lam_a, lam_i, 2, 100 + rep)
    sample_labels(ta, ka, tau, r, wmax, mu, A, c, g, 900 + rep, lab_a, lab_i, lag_out, lagtype, nlag)
    lt = lagtype[:nlag[0]]
    cnt = np.zeros((3, 3))
    for jj in range(3):
        for ii in range(3):
            cnt[ii, jj] = np.sum(lt == jj * 3 + ii)
    nj = np.array([np.sum(ka == 0), np.sum(ka == 1), len(r)])
    print(rep, "A-hat from labels at truth:", (cnt / nj[None, :]).round(3).tolist(), "deferred tau inside stretch %.3f (true %.3f)" % (np.mean(tau[defer] >= sa[defer]), np.mean(tt[defer] >= sa[defer])))
