import json, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from sim import simulate, mean_prod
import fit_naive
from run_proto import SPECS
name, seed, binw = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
iters = int(sys.argv[4]) if len(sys.argv) > 4 else 50
s = dict(SPECS[name.split("+")[0]])
for kv in (sys.argv[5:] if len(sys.argv) > 5 else []):
    k, v = kv.split("="); s[k] = float(v); K = s["n"] / mean_prod(s["alpha"], s["beta"], s["mmax"])
d = simulate(seed, s["T"], s["mu0"], K, s["alpha"], s["beta"], s["mmax"], s["c"], s["p"], s["tt"], s["level"], s["delta"], s["kappa"])
f = fit_naive.fit(d["t"], d["m"], s["T"], s["tt"], s["mmax"], binw=binw if binw > 0 else None, iters=iters)
print(json.dumps(dict(over=sys.argv[5:], iters=iters, name=name, seed=seed, binw=binw, N=int(d["t"].size), trig_true=float(np.mean(d["parent"] >= 0)),
      trig_hat=1 - f["bgfrac"], n_true=s["n"], n_hat=f["n"], alpha=f["alpha"], c=f["c"], p=f["p"], beta=f["beta"])))
