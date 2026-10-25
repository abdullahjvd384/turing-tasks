import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, sys, time
from numba import njit
from sim import make_case, grid_funcs, mfpt, KT

@njit
def fpt(nrep, dt, xg, ag, bg, qs, qe, seed):
    np.random.seed(seed)
    hx = xg[1]-xg[0]; n = xg.shape[0]
    out = np.empty(nrep)
    for r in range(nrep):
        q = qs; t = 0.0
        while q < qe:
            u = q/hx; i = int(u)
            if i >= n-1: i = n-2
            fr = u-i
            a = ag[i]*(1-fr)+ag[i+1]*fr; b = bg[i]*(1-fr)+bg[i+1]*fr
            q = q + a*dt + b*np.sqrt(dt)*np.random.randn()
            if q < 0: q = -q
            t += dt
        out[r] = t
    return out

name = sys.argv[1]; dF = float(sys.argv[2]); dt = float(sys.argv[3])
G, D, Fc = make_case(name)
F = Fc + dF
x, g, d = grid_funcs(G, D)
U = g - F/KT*x
a = d*(-np.gradient(U, x)) + np.gradient(d, x); b = np.sqrt(2*d)
t0 = time.time()
QS,QE=(2.5,9.5) if name=="C" else (3.0,9.0)
ts = fpt(4000, dt, x, a, b, QS, QE, 7)
T = mfpt(G, D, F, QS, QE)
print(f"F={F:.3f} dt={dt} sim mean {ts.mean():.2f} +- {ts.std()/np.sqrt(len(ts)):.2f}  formula {T:.2f}  log10 diff {np.log10(ts.mean()/T):+.4f}  ({time.time()-t0:.0f}s)")
