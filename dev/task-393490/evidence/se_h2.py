"""Observed-information SE of the hidden_2 reference fit (theta from ref_a.jsonl) at the current target; rewrites
its ref_a.jsonl record with the current errors and standard errors."""
import json, math
import numpy as np
import calibrate as Cb
recs = [json.loads(l) for l in open("ref_a.jsonl") if l.strip()]
out = []
for r in recs:
    if r["name"] == "hidden_2":
        segs, conds, s = Cb.data_for("hidden_2", 0)
        m = Cb.O.Model(segs, conds, r["lo"], r["hi"], r["xl"], r["xr"]); th = np.array(r["theta"])
        sd, mineig = Cb.se(m, th, s)
        tab, tba = m.mfpt(th, s["target"], s["a"], s["b"]); tr = Cb.G.truth("hidden_2")
        r.update(tau_ab_ms=tab, tau_ba_ms=tba, err_ln_tau_ab=math.log(tab / tr["tau_ab_ms"]),
                 err_ln_tau_ba=math.log(tba / tr["tau_ba_ms"]), se_ln_tau_ab=float(sd[0]), se_ln_tau_ba=float(sd[1]),
                 hess_min_eig=mineig)
        print({k: v for k, v in r.items() if k != "theta"}, flush=True)
    out.append(r)
open("ref_a.jsonl", "w").writelines(json.dumps(r) + "\n" for r in out)
