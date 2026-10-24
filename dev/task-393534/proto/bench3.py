import sys, time, importlib.util
from pathlib import Path
import numpy as np
P = Path(__file__).resolve().parents[3] / "tasks" / "task-393534" / "solution" / "estimate.py"
s = importlib.util.spec_from_file_location("est", P); E = importlib.util.module_from_spec(s); s.loader.exec_module(E)
d = Path(__file__).parent / "t1" / sys.argv[1]
centre, tk, rs = E.load(d)
p = E.prepare(tk, rs, centre)
print("steps", p["Tm"].shape, "max pending", int((p["hi"] - p["lo"]).max()), "mean 2^n", float(np.mean(2.0 ** (p["hi"] - p["lo"]))))
K = int(sys.argv[2])
sp = E.sparse_steps(p["Tm"], p["Mm"]); ctx = {"K": K, "fb": lambda lam, P_, pi0, lb: (p["Tm"], p["Mm"], lam, P_, pi0, lb, p["lo"], p["hi"], p["jn"], p["wn"], p["nst"], p["days"], E.DT, p["u"], p["g"], *sp)}
th = E.start(p["Tm"], p["Mm"], 1.0, K)
E.objective(th, ctx)
t0 = time.time(); E.objective(th, ctx); print("one eval", time.time() - t0)
t0 = time.time(); r = E.fit(p["Tm"], p["Mm"], ctx); print("fit", time.time() - t0, "nfev", ctx["nfev"], r.fun, r.message)
