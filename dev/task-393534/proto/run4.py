import sys, time
import numpy as np
from gen import simulate
from fit import build, fit_lbfgs, negll_grad, pack_from, fit_hmm, lost
from run1 import report
from run3 import cfg
form, seed, pm, K = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
c = cfg(form, pm, 0.7)
rec, B, A = simulate(seed, c); J = len(rec)
Tm, Mm, starts, nst = build(rec, c["T_open"], c["c"], c["days"], true_count=True)
if len(sys.argv) > 5:   # gradient check
    f0 = fit_hmm(Tm, Mm, starts, nst, K=K, iters=5)
    th = pack_from(f0, K, Tm.shape[1]); f, g = negll_grad(th, Tm, Mm, starts, nst, K)
    for i in [0, K, K + K * K + K, len(th) - 3]:
        e = np.zeros_like(th); e[i] = 1e-5
        print(i, g[i], (negll_grad(th + e, Tm, Mm, starts, nst, K)[0] - negll_grad(th - e, Tm, Mm, starts, nst, K)[0]) / 2e-5)
t0 = time.time()
f = fit_lbfgs(Tm, Mm, starts, nst, K=K)
print(f"{form} {seed} K={K}: {time.time()-t0:.0f}s it {f['it']} ll {f['ll']:.2f} (em60 {f['em_ll']:.2f}) {f['msg']}")
print("lam", np.round(np.sort(f["lam"]), 3))
report(f"lbfgs K{K}", f["beta"], f["lam_bar"], Tm, B, J, c["b"])
