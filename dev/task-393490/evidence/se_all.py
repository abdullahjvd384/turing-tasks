"""Observed-information standard errors of ln tau_ab and ln tau_ba at the reference fit of one shipped hidden file
(Hessian of the penalised log-likelihood by central differences of the exact gradient, pseudo-inverse)."""
import json, sys
import numpy as np
import calibrate as Cb
name = sys.argv[1]
recs = {json.loads(l)["name"]: json.loads(l) for l in open("ref_r0.jsonl")}
r = recs[name]; segs, conds, s = Cb.data_for(name, 0)
m = Cb.O.Model(segs, conds, r["lo"], r["hi"], r["xl"], r["xr"]); th = np.array(r["theta"])
sd, mineig = Cb.se(m, th, s)
out = {"name": name, "se_ln_tau_ab": float(sd[0]), "se_ln_tau_ba": float(sd[1]), "hess_min_eig": mineig,
       "err_ln_tau_ab": r["err_ln_tau_ab"], "err_ln_tau_ba": r["err_ln_tau_ba"]}
open("se.jsonl", "a").write(json.dumps(out) + "\n"); print(out, flush=True)
