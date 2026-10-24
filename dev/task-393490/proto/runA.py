import numpy as np, math, time, sys
from scen import *
import ref
sc = scenario_A()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
t=time.time(); ys, xs = make(sc, seed); print("sim", time.time()-t)
Tt = mfpt(sc["G0"], sc["logD"], sc["target"], sc["a"], sc["b"])
print("truth", Tt)
for f, x in zip(sc["forces"], xs):
    print(f, "frac x<7:", (x<7).mean())
m, th = ref.fit(ys, sc["forces"], sc["dt"])
Te = m.mfpt(th, sc["target"], sc["a"], sc["b"])
print("est", Te, "err ln", [math.log(Te[i]/Tt[i]) for i in range(2)], "sigma", math.exp(th[-1]))
for f in sc["forces"]:
    Tf = mfpt(sc["G0"], sc["logD"], f, sc["a"], sc["b"]); Ef = m.mfpt(th, f, sc["a"], sc["b"])
    print(f, "meas-force err", [round(math.log(Ef[i]/Tf[i]),3) for i in range(2)])
np.save(f"thA_{seed}.npy", th)
