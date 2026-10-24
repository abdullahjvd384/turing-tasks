import numpy as np, math, sys
from scen import *
import naive
sc = globals()["scenario_" + sys.argv[1]]()
x = np.linspace(-4, 24, 2801)
for f in sc["forces"] + [sc["target"]]:
    U = sc["G0"](x) - f * x / KT
    seg = lambda l, h: (x[(x>l)&(x<h)][np.argmax(U[(x>l)&(x<h)])], U[(x>l)&(x<h)].max())
    i1 = seg(2, 6); i2 = seg(8, 13)
    print(f"f={f}: Umin_F={U[(x>-2)&(x<2)].min():.2f} inner {i1[1]:.2f}@{i1[0]:.1f} outer {i2[1]:.2f}@{i2[0]:.1f} Umin_U={U[(x>13)].min():.2f}",
          "T=", [round(t,1) for t in mfpt(sc["G0"], sc["logD"], f, sc["a"], sc["b"])])
Tt = mfpt(sc["G0"], sc["logD"], sc["target"], sc["a"], sc["b"])
T = np.array([mfpt(sc["G0"], sc["logD"], f, sc["a"], sc["b"]) for f in sc["forces"]])
print("truth", Tt)
for name, fn in [("bell", naive.bell_extrap), ("dhs23", lambda F,k,t: naive.dhs_extrap(F,k,t,2/3)), ("dhs12", lambda F,k,t: naive.dhs_extrap(F,k,t,1/2)),
                 ("quad", lambda F,k,t: math.exp(np.polyval(np.polyfit(F, np.log(k), 2), t)))]:
    e = (1/fn(sc["forces"], 1/T[:,0], sc["target"]), 1/fn(sc["forces"], 1/T[:,1], sc["target"]))
    print(name, "on exact per-force MFPTs: err ln", [round(math.log(e[i]/Tt[i]),3) for i in range(2)])
