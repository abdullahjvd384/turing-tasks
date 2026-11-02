import time, numpy as np, gen
spec = dict(W=400, H=250, buf=15, beta=0.05, cell_area=1500, lsd=0.7, rock_frac=0.06, uns_frac=0.08, h=0.8, R=6.0, theta=-1.0)
for sw in (50, 200, 400):
    t = time.time(); s = gen.simulate(spec, 7, sweeps=sw)
    print(sw, "n", s["n"], "all", len(s["xall"]), "Lam", round(s["Lam"]), "q", round(s["q"], 3), "t", round(time.time() - t, 1))
