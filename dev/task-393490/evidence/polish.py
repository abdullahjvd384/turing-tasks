"""Continue a stored reference fit with a long L-BFGS run (no time limit); record the gain and the new errors."""
import json, math, sys, time
import numpy as np
from scipy.optimize import minimize
import calibrate as Cb
O, G = Cb.O, Cb.G
name, out = sys.argv[1], sys.argv[2]
start = sys.argv[3] if len(sys.argv) > 3 else "ref"
recs = {json.loads(l)["name"]: json.loads(l) for l in open("ref_r0.jsonl")}
r = recs[name]; segs, conds, s = Cb.data_for(name, 0)
m = O.Model(segs, conds, r["lo"], r["hi"], r["xl"], r["xr"])
th0 = np.array(r["theta"])
if start != "ref":
    th0 = np.array([json.loads(l) for l in open(start) if json.loads(l)["name"] == name][-1]["theta"])
v0 = -m.value_grad(th0)[0]
tr = G.truth(name)
t0 = time.time(); hist = []
def cb(x):
    hist.append(x.copy())
res = minimize(m.value_grad, th0, jac=True, method="L-BFGS-B", callback=cb, options=dict(maxiter=400, maxcor=30, ftol=1e-13, gtol=1e-7))
v1 = -res.fun
est = m.mfpt(res.x, s["target"], s["a"], s["b"])
rec = {"name": name, "start": start, "gain": v1 - v0, "iters": int(res.nit), "sec": round(time.time() - t0, 1),
       "err_ln_tau_ab": math.log(est[0] / tr["tau_ab_ms"]), "err_ln_tau_ba": math.log(est[1] / tr["tau_ba_ms"]),
       "theta": res.x.tolist(), "pen_loglik": v1, "msg": str(res.message)}
open(out, "a").write(json.dumps(rec) + "\n")
print({k: v for k, v in rec.items() if k != "theta"}, flush=True)
