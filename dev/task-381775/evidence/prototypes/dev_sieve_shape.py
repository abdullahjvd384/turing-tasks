"""What the fine sieve fits on a development dataset: its p per cell and the moments of its G."""
import sys

import numpy as np

import sp_core as sp

tid = int(sys.argv[1]) if len(sys.argv) > 1 else 3
rep = int(sys.argv[2]) if len(sys.argv) > 2 else 0
wd = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
l2 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
y, s, truth, share = sp.gen_type(tid, rep, base=990000)
eng = sp.E2(y, s, sp.fine_cuts(wd)); eng.setup(lam2=l2)
est, x, res = eng.fit(mu0=sp.re_dl(y, s), maxiter=1500)
a = x[:eng.J]; w = np.exp(a - a.max()); w /= w.sum()
lp, p = eng._pvec(x[eng.J:])
c = eng.cuts
mid = np.concatenate([[c[0] - 0.5], 0.5 * (c[:-1] + c[1:]), [c[-1] + 0.5]])
cnt = np.bincount(eng.cell, minlength=eng.M)
print("T%d rep %d width %g lam %g: err %+.4f  sd(G) %.3f  P(theta<0) %.3f"
      % (tid, rep, wd, l2, est - truth, np.sqrt(w @ (eng.theta - est) ** 2), w[eng.theta < 0].sum()))
print("cell mid   n   p_fit  p_true(rescaled to top cell)")
pt = sp.p_eval(sp.TYPES[tid]["p"], mid); pt = pt / pt[-1]
for m_, n_, pf, ptv in zip(mid, cnt, p, pt):
    print("%6.2f %5d  %6.3f  %6.3f" % (m_, n_, pf, ptv))
print("G weights at theta:", " ".join("%.2f:%.3f" % (t_, w_) for t_, w_ in zip(eng.theta, w) if w_ > 0.004))
