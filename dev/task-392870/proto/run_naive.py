"""Run #380007's reference in 'shared' mode (= #393492 model + factor level, no news) on a prototype folder and
compare with its truth.json. usage: python run_naive.py DIR [sweeps]"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import ref380007 as R  # noqa: E402

d = Path(sys.argv[1])
sw = int(sys.argv[2]) if len(sys.argv) > 2 else 200
t0 = time.time()
est, diag = R.fit(str(d), sweeps=sw, fert="shared")
tr = json.load(open(d / "truth.json"))
A = np.asarray(tr["branching_matrix"]); Ah = est["A"]
rho = float(np.max(np.abs(np.linalg.eigvals(Ah))))
out = dict(name=d.name, secs=round(time.time() - t0, 1),
           dA=float(np.abs(Ah - A).max()), drho=rho - tr["spectral_radius"],
           df=(np.asarray(est["f"]) - tr["endogenous_fraction"]).round(4).tolist(),
           A=Ah.round(3).tolist(), Atrue=np.round(A, 3).tolist(), diag={k: diag[k] for k in ("c", "gamma", "D_dwell_s", "C_dwell_s", "C_log_sd")})
print(json.dumps(out))
