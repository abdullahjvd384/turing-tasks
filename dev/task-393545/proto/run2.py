import sys
import time
from gen import simulate
from est3 import Model

cases = [("normal", "switch2", 1.2, 0.7, 0.03, 0.04), ("bimodal", "twoscale", 0.9, 0.6, 0.05, 0.02),
         ("skew", "ar15", 1.5, 0.8, 0.02, 0.05), ("points3", "skewjump", 1.0, 0.5, 0.04, 0.03)]
ci = int(sys.argv[1]); J = int(sys.argv[2]) if len(sys.argv) > 2 else 6
ak, wk, g, b, e0, e1 = cases[ci]
R, X, S, tr = simulate(100 + ci, 3000, 24, g, b, e0, e1, ak, wk)
print("CASE", ci, {k: round(v, 4) for k, v in tr.items()}, flush=True)
t0 = time.time()
m = Model(R, X, J=J).fit(verbose=True)
s = m.summary()
print(f"oracle J={J}: gamma err {s['gamma']-g:+.3f} delta err {s['delta']-tr['delta']:+.4f}", s, f"{time.time()-t0:.0f}s", flush=True)
