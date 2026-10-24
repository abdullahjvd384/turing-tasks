import sys, time, importlib.util
from pathlib import Path
import numpy as np
P = Path(__file__).resolve().parents[3] / "tasks" / "task-393534" / "solution" / "estimate.py"
s = importlib.util.spec_from_file_location("est_bench4", P); E = importlib.util.module_from_spec(s); s.loader.exec_module(E)
d = Path(__file__).parent / "stage" / sys.argv[1]
centre, tk, rs = E.load(d)
p = E.prepare(tk, rs, centre)
sp = E.sparse_steps(p["Tm"], p["Mm"])
ctx = {"K": 6, "fb": lambda lam, P_, pi0, lb: (p["Tm"], p["Mm"], lam, P_, pi0, lb, p["lo"], p["hi"], p["jn"], p["wn"], p["nst"], p["days"], E.DT, p["u"], p["g"], *sp)}
th = E.start(p["Tm"], p["Mm"], 1.0, 6)
f0, g0 = E.objective(th, ctx)
t0 = time.time(); f1, g1 = E.objective(th, ctx); print("one eval", round(time.time() - t0, 3), "f", f1)
