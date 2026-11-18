"""Stochastic EM of the v3 reference started at the true state and parameters (dev). usage: python em_truth.py NAME SWEEPS"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stationarity as ST
E = ST.E
name, sweeps = sys.argv[1], int(sys.argv[2])
init = ST.truth_init(name)
est = E.fit(str(HERE / "data" / name), sweeps=sweeps, verbose=True, init=init)
tr = json.loads((HERE / "data" / name / "truth.json").read_text())
A = np.asarray(est["A"]); At = np.asarray(tr["branching_matrix"])
print("RESULT", name, "A", round(float(np.abs(A - At).max()), 4), "rho", round(est["rho"] - tr["spectral_radius"], 4),
      "f", np.round(np.asarray(est["f"]) - tr["endogenous_fraction"], 4).tolist(),
      "q", np.round(np.asarray(est["q"]) - tr["abandoned_share"], 4).tolist(), "eps", round(est["eps"], 3),
      round(est["delta"], 3))
