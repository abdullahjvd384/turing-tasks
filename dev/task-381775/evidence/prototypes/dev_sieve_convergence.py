"""How many L-BFGS iterations the grid sieve needs before its mean stops moving (dev seeds)."""
import time

import numpy as np
from scipy.optimize import minimize

import sp_core as sp

for tid in (3, 1):
    y, s, truth, share = sp.gen_type(tid, 0, base=990000)
    for wd, l2 in ((0.5, 10.0), (0.25, 1.0), (0.5, 0.0)):
        eng = sp.E2(y, s, sp.fine_cuts(wd)); eng.setup(lam2=l2)
        x0 = np.concatenate([-0.5 * ((eng.theta - 0.2) / 0.35) ** 2, np.zeros(len(eng.freep))])
        bnd = [(-40, 10)] * eng.J + [(eng.lp_lo, eng.lp_hi)] * len(eng.freep)
        t0 = time.perf_counter(); eng.obj(x0); dt = time.perf_counter() - t0
        for mi in (300, 1000, 3000, 10000):
            t0 = time.time()
            res = minimize(lambda x: eng.obj(x), x0, jac=True, method="L-BFGS-B", bounds=bnd,
                           options=dict(maxiter=mi, maxfun=2 * mi, ftol=1e-15, gtol=1e-8, maxcor=30))
            a = res.x[:eng.J]; w = np.exp(a - a.max()); w /= w.sum()
            print("T%d w%.2f l%g maxiter %5d nit %5d f %.4f err %+.4f  %.1fs (%.2f ms/eval)"
                  % (tid, wd, l2, mi, res.nit, res.fun, w @ eng.theta - truth, time.time() - t0,
                     dt * 1e3), flush=True)
