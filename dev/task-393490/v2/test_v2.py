import sys, math, time, json, numpy as np
import estimate2 as E, fam2, graph as Gr
E.TIME_BUDGET = 1e9
p = fam2.A
G0, G1, G2, logD = fam2.build(p)
segs = list(np.load("A_segs.npy"))
conds = [(f, p["dt"]) for f in p["forces"]]
E.T0 = time.time()
m, th = E.estimate(segs, conds, p["xl"], p["xr"], log=lambda s: print(s, flush=True))
print("fit", round(time.time() - E.T0), flush=True)
np.save("A_th2.npy", th); json.dump([m.lo, m.hi], open("A_lohi2.json", "w"))
for tgt in [12.3, 12.6, 12.9, 15.0, 15.3]:
    tr = Gr.times(G0, G1, G2, logD, tgt, p["a"], p["b"], p["xl"], p["xr"])
    est = m.mfpt(th, tgt, p["a"], p["b"])
    print(f"target {tgt}: 2-path reference err ln {math.log(est[0]/tr[0]):+.3f} {math.log(est[1]/tr[1]):+.3f}", flush=True)
