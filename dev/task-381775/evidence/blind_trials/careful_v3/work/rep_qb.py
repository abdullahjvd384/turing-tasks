import numpy as np, time, sys, json, os
from sim import simulate
import est2
# usage: rep_qb.py scenfile out nbins pen
scen = [l.split() for l in open(sys.argv[1]).read().strip().splitlines()]
out = open(sys.argv[2], 'a')
nb = int(sys.argv[3]); pen = float(sys.argv[4])
for g, p, sk, sd in scen:
    if os.path.exists('STOP'):
        break
    y, s, m = simulate(int(sd), g, p, sk)
    t0 = time.time()
    pr = est2.Problem(y, s, K=100, M=160, width=0.05)
    qs = np.quantile(pr.t, np.linspace(0, 1, nb + 1)[1:-1])
    cuts = sorted(set(int(np.argmin(np.abs(pr.edges - q))) for q in qs))
    r = pr.fit(cuts, pen=pen, maxiter=6000)
    lev = np.exp(r['beta'] - r['beta'].max())
    rec = dict(g=g, p=p, s=sk, seed=int(sd), true=m, mean=r['mean'], nit=r['nit'], time=time.time() - t0,
               minratio=float(lev.min()))
    out.write(json.dumps(rec) + '\n'); out.flush()
    print(g, p, sk, sd, 'true', round(m, 3), 'est', round(r['mean'], 3), 'err', round(r['mean'] - m, 3), 'minlev', round(lev.min(), 3), 'nit', r['nit'], 't', round(time.time() - t0), flush=True)
