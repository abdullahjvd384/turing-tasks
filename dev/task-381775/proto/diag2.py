import json, sys
import numpy as np
from sem import *
import gen
d = np.load(sys.argv[1]); sp = gen.SPECS[sys.argv[2]]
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
ch = sp["chart"]
rng = np.random.default_rng(0); n = 400000
xs = np.where(rng.uniform(0, 1, n) < ch["w"], rng.uniform(0, ch["rt"], n), rng.uniform(ch["lo"], ch["hi"], n))
p = np.histogram(xs, EDGES)[0] / n
tau = tt.copy(); lam_a = np.zeros(len(ta)); lam_i = np.zeros(len(r)); d0 = np.zeros(len(r))
H = np.zeros(NB); Hdef = np.zeros(NB); Hfree = np.zeros(NB)
for rep in range(int(sys.argv[3])):
    all_lams(ta, ka, tau, r, wmax, mu, A, c, g, lam_a, lam_i)
    move_taus(ta, ka, tau, r, wlo, whi, defer, sa, wmax, T, mu, A, c, g, p, lam_a, lam_i, 2, 100 + rep)
    sample_d0(tau, r, defer, sa, p, 500 + rep, d0)
    H += np.histogram(d0, EDGES)[0]; Hdef += np.histogram(d0[defer], EDGES)[0]; Hfree += np.histogram(d0[~defer], EDGES)[0]
# true D0 (from true taus): free entries r - tt; deferred unknown -> regenerate is impossible; compare totals
print("true law    ", p.round(3))
print("posterior D0", (H / H.sum()).round(3))
print("free  post  ", (Hfree / Hfree.sum()).round(3))
print("free  truth ", (np.histogram((r - tt)[~defer], EDGES)[0] / (~defer).sum()).round(3))
print("def   post  ", (Hdef / Hdef.sum()).round(3))
