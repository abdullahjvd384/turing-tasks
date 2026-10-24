import numpy as np, math, time
from scen import *
import ref
sc = scenario_A()
ys, xs = make(sc, 1)
m = ref.Model(ys, sc["forces"], sc["dt"])
th = m.init(ys)
print("n", m.n, "h", m.h, "nG", m.nG, flush=True)
m.value_grad(th)
t=time.time(); v,g=m.value_grad(th); print("value_grad", time.time()-t, flush=True)
import cProfile, pstats
cProfile.run("m.value_grad(th)", "prof.out")
pstats.Stats("prof.out").sort_stats("tottime").print_stats(6)
