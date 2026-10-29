"""Profile check for cmp_v on one file: nll at the fitted A vs at the true A (mu and bands re-optimised)."""
import json, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
sys.dont_write_bytecode = True
sys.path.insert(0, ".")
import generate_data_v1 as G
exec(open("cmp_v.py").read().split("def main")[0])
import gen_v
name = sys.argv[1]
d = f"benchv/{name}"
c = pd.read_csv(d + "/cases.csv"); V = pd.read_csv(d + "/travel.csv").volume.to_numpy(float)
s = json.load(open(d + "/surveillance.json"))
W = WhittleV(c.onset.to_numpy(float), c.age_group.to_numpy(int), V, s["days"], s["pi_symptom"], s["pi_trace"])
A_true = G.matrix(gen_v.BENCH[name])
A_fit, mu, se = W.fit()
x_fit = np.concatenate([np.log(A_fit.ravel()), np.log(mu), np.log(se)])
f_fit = W.nll(x_fit)
def prof(A):
    f = lambda y: W.nll(np.concatenate([np.log(A.ravel()), y]))
    r = minimize(f, x_fit[9:], method="L-BFGS-B", options={"maxiter": 3000, "ftol": 1e-12})
    return r.fun
print("rho fit", max(abs(np.linalg.eigvals(A_fit))), "nll fit", f_fit)
print("rho true", max(abs(np.linalg.eigvals(A_true))), "nll at true A (profiled)", prof(A_true))
print("A fit\n", A_fit.round(3), "\nA true\n", A_true.round(3))
