import numpy as np, math
from scen import *
import ref
sc = scenario_A()
G0, logD = sc["G0"], sc["logD"]
ys, xs = make(dict(sc, nobs=3000), 1)
for kn in [1.5, 1.0, 0.75, 0.6]:
    m = ref.Model(ys, sc["forces"], sc["dt"], nG=int(round((26+4)/kn))+3)
    Gt = G0(m.x); Gt -= Gt.min()
    c = np.linalg.lstsq(m.BG, Gt, rcond=None)[0]
    d = np.linalg.lstsq(m.BD, logD(m.edges[1:-1]), rcond=None)[0]
    th = np.concatenate([c, d, [0.0]])
    e14 = [math.log(a/b) for a,b in zip(m.mfpt(th, 14.0, 0, 16), mfpt(G0, logD, 14.0, 0, 16))]
    et = [math.log(a/b) for a,b in zip(m.mfpt(th, 12.6, 0, 16), mfpt(G0, logD, 12.6, 0, 16))]
    print(kn, m.nG, "err14", np.round(e14,3), "errT", np.round(et,3), "rough", round(((np.diff(c,2))**2).sum(),1), "logD fit err", np.abs(m.BD@d-logD(m.edges[1:-1])).max())
