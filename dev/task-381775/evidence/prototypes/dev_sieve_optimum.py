"""Is the fine sieve's error on the smooth-ramp type a local optimum or a property of the fit?

Compares the penalised objective at (i) the optimum reached from the default start (p flat),
(ii) the truth projected on the grid and the cells, (iii) the optimum reached from the truth,
(iv) the optimum reached from the reference's fit. Development seeds only.
"""
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

import sp_core as sp

tid = int(sys.argv[1]) if len(sys.argv) > 1 else 3
rep = int(sys.argv[2]) if len(sys.argv) > 2 else 0
y, s, truth, share = sp.gen_type(tid, rep, base=990000)
spec = sp.TYPES[tid]


def run(eng, x0, mi=3000):
    bnd = [(-40, 10)] * eng.J + [(eng.lp_lo, eng.lp_hi)] * len(eng.freep)
    x0 = np.clip(x0, [b[0] for b in bnd], [b[1] for b in bnd])
    res = minimize(lambda x: eng.obj(x), x0, jac=True, method="L-BFGS-B", bounds=bnd,
                   options=dict(maxiter=mi, maxfun=2 * mi, ftol=1e-15, gtol=1e-8, maxcor=30))
    a = res.x[:eng.J]; w = np.exp(a - a.max()); w /= w.sum()
    return res.fun, w @ eng.theta - truth, res.x


def cell_mid(eng):
    c = eng.cuts
    return np.concatenate([[c[0] - 0.5], 0.5 * (c[:-1] + c[1:]), [c[-1] + 0.5]])


ref_est, info = sp.reference(y, s)
e1 = sp.E1(y, s)
xr = np.array(info["x"]); C, R = info["C"], info["R"]
print("T%d rep %d truth %.3f  reference err %+.4f (C=%d R=%d)" % (tid, rep, truth, ref_est - truth, C, R))
for wd, l2 in ((0.5, 0.0), (0.5, 10.0), (0.25, 1.0), (1.0, 1.0)):
    eng = sp.E2(y, s, sp.fine_cuts(wd)); eng.setup(lam2=l2)
    mid = cell_mid(eng)
    # truth projected: G density on the grid (by a large sample), p at the cell midpoints
    th = sp.g_draw(spec["G"], 2_000_000, np.random.default_rng(5))
    wt = np.histogram(th, bins=np.concatenate([eng.theta - 0.025, [eng.theta[-1] + 0.025]]))[0] + 1e-3
    pt = sp.p_eval(spec["p"], mid)
    x_true = np.concatenate([np.log(wt / wt.sum()), np.log(pt[eng.freep] / pt[eng.ref])])
    # reference fit projected
    al, mu, lt = e1.split(xr, C, R)[:3]
    pi = np.exp(al - al.max()); pi /= pi.sum()
    wr = sum(pi[c] * norm.pdf(eng.theta, mu[c], max(np.exp(lt[c]), 0.03)) for c in range(C)) + 1e-9
    pr = e1.p_curve(xr, C, R, mid)
    x_ref = np.concatenate([np.log(wr / wr.sum()), np.log(pr[eng.freep] / pr[eng.ref])])
    f0, e0, _ = run(eng, np.concatenate([-0.5 * ((eng.theta - 0.2) / 0.35) ** 2, np.zeros(len(eng.freep))]))
    ft = eng.obj(x_true)[0]
    f1, er1, _ = run(eng, x_true)
    f2, er2, _ = run(eng, x_ref)
    print("  width %.2f lam %g: default start f=%.3f err %+.4f | at truth f=%.3f | from truth f=%.3f"
          " err %+.4f | from reference f=%.3f err %+.4f" % (wd, l2, f0, e0, ft, f1, er1, f2, er2),
          flush=True)
