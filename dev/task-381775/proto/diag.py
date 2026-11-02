import json, sys
import numpy as np
import sem
from sem import *

d = np.load(sys.argv[1]); spec = json.load(open(sys.argv[2]))
import gen
sp = gen.SPECS[sys.argv[3]]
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
A = np.asarray(sp["A"], float); c = np.asarray(sp["c"], float); g = np.asarray(sp["g"], float)
lam_bar = np.linalg.solve(np.eye(3) - A, np.asarray(sp["m"]))
mu = np.asarray(sp["m"], float)
ch = sp["chart"]; wid = np.diff(EDGES)
# true delay law as histogram
xs = np.where(np.random.default_rng(0).uniform(0, 1, 400000) < ch["w"], np.random.default_rng(1).uniform(0, ch["rt"], 400000), np.random.default_rng(2).uniform(ch["lo"], ch["hi"], 400000))
p = np.histogram(xs, EDGES)[0] / 400000.0
print("true p", p.round(3))
print("deferred share", defer.mean(), "true tau within window", np.mean((tt >= wlo - 1e-6) & (tt <= whi + 1e-6)))
tau = tt.copy()
lam_a = np.zeros(len(ta)); lam_i = np.zeros(len(r))
all_lams(ta, ka, tau, r, wmax, mu, A, c, g, lam_a, lam_i)
# run one tau sweep at the truth, many times, record how far tau moves
for rep in range(3):
    tau2 = tau.copy(); la = lam_a.copy(); li = lam_i.copy()
    move_taus(ta, ka, tau2, r, wlo, whi, defer, sa, wmax, T, mu, A, c, g, p, la, li, 2, 100 + rep)
    dd = tau2 - tt
    print("rep", rep, "|tau-true|<2s: free %.3f deferred %.3f ; median shift free %.2f deferred %.2f" % (
        np.mean(np.abs(dd[~defer]) < 2), np.mean(np.abs(dd[defer]) < 2), np.median(dd[~defer]), np.median(dd[defer])))
    print("   deferred: share placed inside stretch (tau>=sa): sampled %.3f true %.3f" % (np.mean(tau2[defer] >= sa[defer]), np.mean(tt[defer] >= sa[defer])))
d0t = r - tt
rt = d0t < 1.0
for name, msk in [("free rt", (~defer) & rt), ("free delayed", (~defer) & ~rt), ("def rt", defer & rt), ("def delayed", defer & ~rt)]:
    print(name, msk.sum(), "within2s %.3f" % np.mean(np.abs(tau2[msk] - tt[msk]) < 2), "median (tau-true) %.2f" % np.median(tau2[msk] - tt[msk]))
