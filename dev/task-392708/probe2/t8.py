import os
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import fit3
import mg
import so2
from p8 import spec

s = spec(1)
d = mg.simulate(s, 1201)
t = mg.observe(d, s, 1201)
T = d["T"]
print("K", s["K"], "n", len(t), {k: round(v, 3) for k, v in s.items()}, "share", round(s["nu"] * T / len(t), 3))
D = fit3.tod_shape(t)
t0 = time.time()
init = so2.fit(t, T, [s["K"]])
print("so2 s", round(time.time() - t0, 1), [round(float(v), 2) for v in init[s["K"]][1]])
t0 = time.time()
x, ll = fit3.fit_K(t, T, s["K"], init[s["K"]][1], D)
print("fit_K s", round(time.time() - t0), "LL", round(ll, 1), {k: round(v, 3) for k, v in x.items()})
