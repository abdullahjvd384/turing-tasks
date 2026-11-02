import os, time, json
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, gen, est
from run1 import SPECS
spec = SPECS[0]
s = gen.simulate(spec, 100, sweeps=150)
P = est.prep(s["x"], s["y"], spec["W"], spec["H"], s["rocks"], s["uns"])
t = time.time(); r = est.fit_gmrf(P, np.arange(5.0, 7.01, 0.5)); print(time.time() - t, s["q"], {k: v for k, v in r.items() if k != "crit"}, np.round(r["crit"], 1))
