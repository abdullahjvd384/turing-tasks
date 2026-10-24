import numpy as np, time, numba as nb
import ref, fbfast
from scen import *
from scipy.linalg import expm
from model import generator
sc = scenario_A(); ys, xs = make(sc, 1)
m = ref.Model(ys, sc["forces"], sc["dt"]); th = m.init(ys)
G, lnD, sig = m.build(th); sig = 1.0
Ps=[]; pis=[]
for f in sc["forces"]:
    U = G - f*m.x/4.11; P = np.maximum(expm(generator(U, np.exp(lnD), m.h)*sc["dt"]), 1e-300); Ps.append(P)
    p=np.exp(-(U-U.min())); pis.append(p/p.sum())
Ps=np.array(Ps); pis=np.array(pis)
r1 = ref.fb_all(m.ys, m.starts, m.lens, m.x, sig, Ps, pis, 29, m.tidx)
for th_ in [1, 4]:
    nb.set_num_threads(th_)
    fbfast.fb_all(m.ys[:500], m.starts[:1]*0, np.array([500]), m.x, sig, Ps, pis, 29, m.tidx[:1])
    t=time.time(); r2 = fbfast.fb_all(m.ys, m.starts, m.lens, m.x, sig, Ps, pis, 29, m.tidx); print(th_, "fast", time.time()-t, flush=True)
print("ll diff", r1[0]-r2[0]); print("N maxdiff", np.abs(r1[1]-r2[1]).max(), "s2", r1[2]-r2[2], "g0", np.abs(r1[3]-r2[3]).max())
