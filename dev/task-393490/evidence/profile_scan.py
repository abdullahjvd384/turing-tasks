"""Profile likelihood of each scored quantity at truth +- tolerance on the shipped hidden files (task 393490).

usage: python profile_scan.py <ref_records.jsonl> <out.jsonl> <tol_ab> <tol_ba> <name> [<name> ...]
For each hidden file, starting from the reference fit recorded with its theta (calibrate.py, r = 0), it maximises
the penalised log-likelihood with ln tau_ab (or ln tau_ba) pinned at ln truth +- tolerance (quadratic constraint,
weight 1e5), every other parameter free, and records the drop from the unconstrained maximum. The tolerance passes
the identifiability rule when every drop is at least 3.0 (the 2-df 95% threshold of the reviewers)."""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

import calibrate as Cb

O, G = Cb.O, Cb.G
KAPPA = 1e5


def main():
    recs = {json.loads(l)["name"]: json.loads(l) for l in open(sys.argv[1]) if json.loads(l).get("r") == 0
            and json.loads(l).get("method") == "ref"}
    out, tols = sys.argv[2], {"ab": float(sys.argv[3]), "ba": float(sys.argv[4])}
    for name in sys.argv[5:]:
        rec = recs[name]
        segs, conds, s = Cb.data_for(name, 0)
        m = O.Model(segs, conds, rec["lo"], rec["hi"], rec["xl"], rec["xr"])
        th0 = np.array(rec["theta"])
        tr = G.truth(name)
        v0 = -m.value_grad(th0)[0]
        for j, key in enumerate(("ab", "ba")):
            if os.environ.get("PROFILE_ONLY") and key != os.environ["PROFILE_ONLY"]:
                continue
            for side in ((int(os.environ["PROFILE_SIDE"]),) if os.environ.get("PROFILE_SIDE") else (-1, 1)):
                t0 = time.time()
                q0 = math.log(tr[f"tau_{key}_ms"]) + side * tols[key]
                q = lambda x: math.log(m.mfpt(x, s["target"], s["a"], s["b"], h=0.1)[j])   # constraint on a 0.1-nm graph

                def f(x):
                    v, g = m.value_grad(x)
                    d = q(x) - q0
                    e = 1e-5
                    gq = np.array([(q(x + e * np.eye(len(x))[i]) - q(x - e * np.eye(len(x))[i])) / (2 * e)
                                   for i in range(len(x))])
                    return v + KAPPA * d * d, g + 2 * KAPPA * d * gq

                r = minimize(f, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=150, maxcor=20))
                v1 = -m.value_grad(r.x)[0]
                fine = math.log(m.mfpt(r.x, s["target"], s["a"], s["b"])[j])
                res = {"name": name, "quantity": f"tau_{key}_ms", "side": side, "pinned_ln_err": side * tols[key],
                       "achieved_ln_err": fine - math.log(tr[f"tau_{key}_ms"]),
                       "achieved_ln_err_constraint_grid": q(r.x) - math.log(tr[f"tau_{key}_ms"]), "drop": v0 - v1,
                       "iters": int(r.nit), "sec": round(time.time() - t0, 1)}
                with open(out, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(res) + "\n")
                print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
