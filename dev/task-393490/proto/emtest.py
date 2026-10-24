import numpy as np, math, time, sys
from scen import *
import oracle_draft as O
sc = scenario_A()
sc["logD"] = logD_fn(10.0, [(math.log(0.35), 11.0, 3.0)])
ys, xs = make(sc, 1)
conds = [(f, sc["dt"]) for f in sc["forces"]]
allY = np.concatenate(ys); lo = np.quantile(allY, 0.0005) - 1; hi = np.quantile(allY, 0.9995) + 1
m = O.Model(ys, conds, lo, hi)
th = O.initial(m, ys, conds)





O.T0 = time.time()
th = O.run_em(m, th, 60, float("inf"), log=lambda s: print(s, flush=True))
truth = mfpt(sc["G0"], sc["logD"], sc["target"], 0, 16)
est = m.mfpt(th, sc["target"], 0, 16)
print("EM est", est, "truth", truth, "err", [math.log(a / b) for a, b in zip(est, truth)], flush=True)
for f in sc["forces"]:
    print(f, [round(math.log(a / b), 3) for a, b in zip(m.mfpt(th, f, 0, 16), mfpt(sc["G0"], sc["logD"], f, 0, 16))])
th2 = O.run_lbfgs(m, th, 60, float("inf"))
est = m.mfpt(th2, sc["target"], 0, 16)
print("polish est", est, "err", [math.log(a / b) for a, b in zip(est, truth)], "val", m.value_grad(th2)[0], "t", time.time() - O.T0, flush=True)
