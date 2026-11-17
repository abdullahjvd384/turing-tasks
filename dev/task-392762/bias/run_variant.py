"""Fit an estimator module on a calibration folder and print its signed errors (dev only).
usage: python run_variant.py MODULE DATA_DIR OUT_JSON"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
mod = __import__(sys.argv[1])
data, out = sys.argv[2], sys.argv[3]
t0 = time.time()
est, diag = mod.fit(data)
ans = mod.answer(est)
tr = json.loads((Path(data) / "truth.json").read_text())
A = np.asarray(tr["branching_matrix"]); Ah = np.asarray(ans["branching_matrix"])
rho = lambda X: float(np.max(np.abs(np.linalg.eigvals(X))))
res = dict(module=sys.argv[1], data=Path(data).name, seconds=round(time.time() - t0, 1), answer=ans,
           A_max=round(float(np.abs(Ah - A).max()), 4), drho=round(rho(Ah) - rho(A), 4),
           df=np.round(np.asarray(ans["endogenous_fraction"]) - tr["endogenous_fraction"], 4).tolist(),
           da=np.round(np.asarray(ans["anticipatory_fraction"]) - tr["anticipatory_fraction"], 4).tolist(),
           c=diag["c"], gamma=diag["gamma"])
Path(out).write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "answer"}))
