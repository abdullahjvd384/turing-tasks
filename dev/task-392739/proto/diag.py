import os, sys, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
sys.path.insert(0, r"C:\Users\abdul\OneDrive\Desktop\Turing-tasks\tasks\task-392739\tests")
sys.path.insert(0, r"C:\Users\abdul\OneDrive\Desktop\Turing-tasks\tasks\task-392739\solution")
import generate_data as G
import importlib
E = importlib.import_module(os.environ.get("EST", "estimate"))
from scipy.optimize import linear_sum_assignment

name = sys.argv[1]
X, A, meta = G.make(name)
info = {}
t0 = time.time()
Ah = E.identify(X, info=info)
C = np.abs(Ah.T @ A)
ri, ci = linear_sum_assignment(-C)
ang = np.degrees(np.arccos(np.clip(C[ri, ci], 0, 1)))
print(name, "r", meta["r"], "rhat", Ah.shape[1], f"{time.time()-t0:.0f}s", "ratios1", info.get("ratios1"), "ratios2", info.get("ratios2"))
for a, c in zip(ang, ci):
    p = meta["sources"][c]
    print(f"   {p['kind']:9s} blur={p['blur']:.2f} sd={p['scale']:.2f} angle={a:.2f}")
missed = set(range(meta["r"])) - set(ci)
for c in missed:
    p = meta["sources"][c]
    print(f"   MISSED {p['kind']} blur={p['blur']:.2f} sd={p['scale']:.2f}")
