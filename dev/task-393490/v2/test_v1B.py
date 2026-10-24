import sys, math, time, json, numpy as np
sys.path.insert(0, "../../../tasks/task-393490/solution")
import estimate as O
import fam2, graph as Gr, sim2
O.TIME_BUDGET = 1e9
p = fam2.B
G0, G1, G2, logD = fam2.build(p)
x = np.linspace(-4, 24, 2801)
for nm, G in (("G1", G1), ("G2", G2)):
    print(nm, "max|G''|", round(np.abs(np.gradient(np.gradient(G(x), x), x)).max(), 2), flush=True)
for f in p["forces"] + [12.3, 12.6, 15.0, 15.3]:
    print("f", f, "T", [round(v, 1) for v in Gr.times(G0, G1, G2, logD, f, p["a"], p["b"], p["xl"], p["xr"])], flush=True)
t0 = time.time()
segs = sim2.simulate(G0, G1, G2, logD, p["xl"], p["xr"], p["forces"], [p["dt"]] * 5, [60000] * 5, 1.0, 12)
print("sim", round(time.time() - t0), flush=True)
np.save("B_segs.npy", np.array(segs))
conds = [(f, p["dt"]) for f in p["forces"]]
O.T0 = time.time()
m, th = O.estimate(segs, conds)
print("fit", round(time.time() - O.T0), flush=True)
for tgt in [12.3, 12.6, 12.9, 15.0, 15.3] + p["forces"]:
    tr = Gr.times(G0, G1, G2, logD, tgt, p["a"], p["b"], p["xl"], p["xr"])
    est = m.mfpt(th, tgt, p["a"], p["b"])
    print(f"force {tgt}: 1D-reference err ln {math.log(est[0]/tr[0]):+.3f} {math.log(est[1]/tr[1]):+.3f}", flush=True)
