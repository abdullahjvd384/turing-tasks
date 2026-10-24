import sys, math, time, json, numpy as np
sys.path.insert(0, "../../../tasks/task-393490/solution")
import estimate as O
import fam2, graph as Gr, sim2
O.TIME_BUDGET = 1e9
p = fam2.A
G0, G1, G2, logD = fam2.build(p)
t0 = time.time()
segs = sim2.simulate(G0, G1, G2, logD, p["xl"], p["xr"], p["forces"], [p["dt"]] * 5, [60000] * 5, 1.0, 11)
print("sim", round(time.time() - t0), flush=True)
np.save("A_segs.npy", np.array(segs))
conds = [(f, p["dt"]) for f in p["forces"]]
O.T0 = time.time()
m, th = O.estimate(segs, conds)
print("fit", round(time.time() - O.T0), flush=True)
for tgt in [12.3, 12.6, 12.9, 15.0, 15.3]:
    tr = Gr.times(G0, G1, G2, logD, tgt, p["a"], p["b"], p["xl"], p["xr"])
    est = m.mfpt(th, tgt, p["a"], p["b"])
    print(f"target {tgt}: 1D-reference err ln {math.log(est[0]/tr[0]):+.3f} {math.log(est[1]/tr[1]):+.3f}", flush=True)
for f in p["forces"]:
    tr = Gr.times(G0, G1, G2, logD, f, p["a"], p["b"], p["xl"], p["xr"])
    est = m.mfpt(th, f, p["a"], p["b"])
    print(f"measured {f}: err ln {math.log(est[0]/tr[0]):+.3f} {math.log(est[1]/tr[1]):+.3f}", flush=True)
np.save("A_th1d.npy", th); json.dump([m.lo, m.hi], open("A_lohi.json", "w"))
