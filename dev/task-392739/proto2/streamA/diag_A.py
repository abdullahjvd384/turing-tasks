"""Isolation tests for ref_sem: (a) every infection detected, constant level; (b) partial detection, constant level;
(c) partial detection, switching level. Data from proto2/sim.py with the b11 parameters."""
import sys, json, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import simulate
import ref_sem as R
tr = json.loads((Path(__file__).resolve().parents[1] / "bench/truth.json").read_text())["b11"]
A = np.array(tr["A"]); mu = np.array(tr["mu"]); T = 1460.0
case = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 5
pi0, pi1, form = {"a": (1.0, 0.0, "const"), "b": (0.25, 0.75, "const"), "c": (0.25, 0.75, "switch")}[case]
td, cd, ninf = simulate(seed, A, mu, pi0, pi1, T, 3.0, 6.0, form)
t0 = time.time()
Ah, rho, hist = R.run(td.astype(float), cd.astype(np.int64), T, pi0, pi1, iters=int(sys.argv[3]) if len(sys.argv) > 3 else 120, avg=60, log=sys.stdout, fix_level=('fix' in sys.argv))
print(json.dumps(dict(case=case, seed=seed, inf=int(ninf), det=len(td), rho_true=tr["rho"], rho_hat=float(rho),
                      A_hat=np.round(Ah, 3).tolist(), sec=round(time.time() - t0))), flush=True)
