import json, math, os, sys, time
sys.path.insert(0, "tasks/task-404510/tests"); sys.path.insert(0, "tasks/task-404510/solution")
import numpy as np, generate_data as g, estimate as e
name, seed = sys.argv[1], int(sys.argv[2])
spec = dict(g.SPECS[name]); spec["level"] = dict(form="jump", tau=1e9, sd=1e-9)
t, m, par, rec = g.simulate(spec, seed)
beta = spec["b"] * math.log(10); K = spec["n"] / g.mean_productivity(spec["alpha"], beta)
mu0 = g.N_TARGET * (1 - spec["n"]) / g.T_END
fr = dict(K=K, alpha=spec["alpha"], c=spec["c"], p=spec["p"], beta=beta, mu0=mu0, delta=spec["delta"], kappa=spec["kappa"],
          init=(t.astype(float), m.astype(float), ~rec, par.astype(np.int64)))
e.N_PILOT = 0; os.environ["ETAS_TRACE"] = "1"
nl_true = int(np.sum(np.isin(np.where(~rec)[0], par[par >= 0])))
print("true missing", int((~rec).sum()), "true non-leaf missing", nl_true, file=sys.stderr)
est, ns = e.run_chain(t[rec], m[rec], g.T_END, 1, time.time() + 1e6, freeze=fr)
print(json.dumps(dict(true_miss=int((~rec).sum()), est_miss=float(est[4]))))
