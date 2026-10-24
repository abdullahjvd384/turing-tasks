import numpy as np, math, sys
from scen import *
import naive
sc = scenario_A()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
ys, xs = make(sc, seed)
Tt = mfpt(sc["G0"], sc["logD"], sc["target"], sc["a"], sc["b"])
print("truth", Tt)
kf, ku = [], []
for y, f in zip(ys, sc["forces"]):
    a, b = naive.hmm2(y, sc["dt"])
    kf.append(a); ku.append(b)
    Tf = mfpt(sc["G0"], sc["logD"], f, sc["a"], sc["b"])
    print(f, "hmm2 1/k", 1/a, 1/b, "true", Tf)
for name, fn in [("bell", naive.bell_extrap), ("dhs23", lambda F,k,t: naive.dhs_extrap(F,k,t,2/3)), ("dhs12", lambda F,k,t: naive.dhs_extrap(F,k,t,1/2))]:
    e = (1/fn(sc["forces"], kf, sc["target"]), 1/fn(sc["forces"], ku, sc["target"]))
    print(name, e, "err ln", [round(math.log(e[i]/Tt[i]),3) for i in range(2)])
e = naive.hist_km(ys, sc["forces"], sc["dt"], sc["target"], sc["a"], sc["b"])
print("hist_km", e, "err ln", [round(math.log(e[i]/Tt[i]),3) for i in range(2)])
