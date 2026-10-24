import numpy as np, math
from scen import *
import ref
sc = scenario_A()
G0 = sc["G0"]
ys, xs = make(dict(sc, nobs=3000), 1)
for w in [2.0, 3.0]:
    logD = logD_fn(10.0, [(math.log(0.35), 11.0, w)])
    for nD in [7, 11, 14, 18]:
        m = ref.Model(ys, sc["forces"], sc["dt"], nG=43, nD=nD)
        Gt = G0(m.x); Gt -= Gt.min()
        c = np.linalg.lstsq(m.BG, Gt, rcond=None)[0]
        d = np.linalg.lstsq(m.BD, logD(m.edges[1:-1]), rcond=None)[0]
        th = np.concatenate([c, d, [0.0]])
        e14 = [math.log(a/b) for a,b in zip(m.mfpt(th, 14.0, 0, 16), mfpt(G0, logD, 14.0, 0, 16))]
        et = [math.log(a/b) for a,b in zip(m.mfpt(th, 12.6, 0, 16), mfpt(G0, logD, 12.6, 0, 16))]
        print(w, nD, "err14", np.round(e14,3), "errT", np.round(et,3), "logD err", round(np.abs(m.BD@d-logD(m.edges[1:-1])).max(),3))
