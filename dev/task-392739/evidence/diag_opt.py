"""Optimiser check for the reference on one calibration realisation: nll at the fitted A (best of the shipped starts)
vs at the true A with mu and the noise bands re-optimised. usage: python diag_opt.py <spec> <k>"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tasks/task-392739/tests"))
sys.path.insert(0, str(ROOT / "tasks/task-392739/solution"))
import generate_data as G  # noqa: E402
import estimate as E  # noqa: E402

spec, k = sys.argv[1], int(sys.argv[2])
G.SPECS["_d"] = dict(G.SPECS[spec], seed=G.SPECS[spec]["seed"] + 1000 * k)
tim, grp, det, imp, A_true, V, eta = G.simulate(G.SPECS["_d"])
on = np.round(tim[det] * 24) / 24
W = E.Whittle(on, grp[det], V, G.SPECS[spec]["pi_symptom"], G.SPECS[spec]["pi_trace"])
res = [E._solve(((on, grp[det], V, G.SPECS[spec]["pi_symptom"], G.SPECS[spec]["pi_trace"]), a0, None, True))
       for a0 in [np.full(9, 0.08), np.full(9, 0.2)]]
fun, x = min(res, key=lambda r: r[0])
A_fit = np.exp(x[:9]).reshape(3, 3)
f = lambda y: W.nll(np.concatenate([np.log(A_true.ravel()), y]))
rt = minimize(f, x[9:], method="L-BFGS-B", options={"maxiter": 5000, "ftol": 1e-13})
# also: start the full fit FROM the truth
rt2 = minimize(W.nll, np.concatenate([np.log(A_true.ravel()), rt.x]), method="L-BFGS-B",
               options={"maxiter": 5000, "ftol": 1e-13, "gtol": 1e-8})
A2 = np.exp(rt2.x[:9]).reshape(3, 3)
rho = lambda A: max(abs(np.linalg.eigvals(A)))
print(f"fit rho {rho(A_fit):.4f} nll {fun:.3f} | truth rho {rho(A_true):.4f} profiled nll {rt.fun:.3f} | "
      f"fit from truth rho {rho(A2):.4f} nll {rt2.fun:.3f}")
