import numpy as np, math, time
from scen import *
import ref
sc = scenario_A()
sc["nobs"] = 3000
ys, xs = make(sc, 1)
m = ref.Model(ys, sc["forces"], sc["dt"], h=0.5)
th = m.init(ys)
th = th + 0.05*np.random.default_rng(0).standard_normal(len(th))
t=time.time(); v, g = m.value_grad(th); print("t", time.time()-t)
t=time.time(); v, g = m.value_grad(th); print("t", time.time()-t)
for j in [0, 3, 8, m.nG+1, m.nG+3, len(th)-1]:
    e = np.zeros(len(th)); e[j] = 1e-5
    fd = (m.value_grad(th+e)[0] - m.value_grad(th-e)[0]) / 2e-5
    print(j, g[j], fd)
