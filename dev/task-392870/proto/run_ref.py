"""usage: python run_ref.py DIR [sweeps] [key=val ...]: run the news reference, compare with truth.json."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import estimate as R
d = Path(sys.argv[1]); sw = int(sys.argv[2]) if len(sys.argv) > 2 else 200
kw = {}
for a in sys.argv[3:]:
    k, v = a.split("="); kw[k] = (v == "1") if v in ("0", "1") else v
t0 = time.time()
est, diag = R.fit(str(d), sweeps=sw, verbose=True, **kw)
tr = json.load(open(d / "truth.json"))
A = np.asarray(tr["branching_matrix"]); Ah = est["A"]
rho = float(np.max(np.abs(np.linalg.eigvals(Ah))))
print("RESULT", json.dumps(dict(name=d.name, kw=kw, secs=round(time.time() - t0, 1), dA=round(float(np.abs(Ah - A).max()), 4),
      drho=round(rho - tr["spectral_radius"], 4), df=(np.asarray(est["f"]) - tr["endogenous_fraction"]).round(4).tolist(),
      dn=(np.asarray(est["n"]) - tr["news_fraction"]).round(4).tolist(), diag={k: diag[k] for k in ("nu_per_day", "alpha", "load", "events", "c", "gamma")},
      ntrue=tr["n_news_events"])))
