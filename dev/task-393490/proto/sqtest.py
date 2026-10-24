import numpy as np, math, time, sys
import numba as nb
from scen import *
import oracle_draft as O
nb.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
sc = scenario_A()
sc["logD"] = logD_fn(10.0, [(math.log(0.35), 11.0, 3.0)])
ys, xs = make(sc, 1)
conds = [(f, sc["dt"]) for f in sc["forces"]]
truth = mfpt(sc["G0"], sc["logD"], sc["target"], 0, 16)
allY = np.concatenate(ys); lo = np.quantile(allY, 0.0005) - 1; hi = np.quantile(allY, 0.9995) + 1
O.T0 = time.time()
m = O.Model(ys, conds, lo, hi)
th = O.initial(m, ys, conds)
print("init sig", math.exp(th[-1]), "D0", math.exp(th[m.nG]), flush=True)
sub = O.Model([y[:15000] for y in ys], conds, lo, hi)
th = O.run_em(sub, th, 40, float("inf"), tol=0.2, log=lambda s: print("sub", s, flush=True))
print("sub done err", [round(math.log(a / b), 3) for a, b in zip(sub.mfpt(th, sc["target"], 0, 16), truth)], time.time() - O.T0, flush=True)
th = O.run_em(m, th, 40, float("inf"), tol=0.5, log=lambda s: print(s, flush=True))
print("full EM err", [round(math.log(a / b), 3) for a, b in zip(m.mfpt(th, sc["target"], 0, 16), truth)], time.time() - O.T0, flush=True)
th = O.run_lbfgs(m, th, 40, float("inf"))
print("polish err", [round(math.log(a / b), 3) for a, b in zip(m.mfpt(th, sc["target"], 0, 16), truth)], "val", m.value_grad(th)[0], time.time() - O.T0, flush=True)
