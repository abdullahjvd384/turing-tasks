"""Trace one reference fit: A, spectral radius and nll every 20 objective evaluations (convergence speed check)."""
import os, sys, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-404499")
sys.path.insert(0, os.path.join(TASK, "tests")); sys.path.insert(0, os.path.join(TASK, "solution"))
import generate_data as gd, estimate as E
name, r = sys.argv[1], int(sys.argv[2])
spec = gd.SPECS[name]; sim = gd.simulate(spec, np.random.default_rng(spec["seed"] + 100000 * r))
At = np.array(spec["A"])
P = E.Problem(sim["counts"], sim["mask"])
x0 = E.pack(np.full((3, 3), 0.08) + np.eye(3) * 0.15, [3.0] * 3, [0.6] * 3, P.LEVEL_START)
t0 = time.time(); n = [0]; hist = []
def fun(x):
    f, g = P.nll_grad(x); n[0] += 1
    if n[0] % 20 == 0:
        A = x[:9].reshape(3, 3)
        hist.append((n[0], time.time() - t0, f, A.copy()))
        print(f"eval {n[0]:4d} {time.time() - t0:6.0f}s nll {f:.3f} dA {np.abs(A - At).max():.4f} rho {max(abs(np.linalg.eigvals(A))):.4f} lev {np.round(np.exp(x[15:]), 3).tolist()}", flush=True)
    return f, g
r1 = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=E.KERNEL_BOUNDS + list(P.LEVEL_BOUNDS),
              options=dict(maxiter=2000, maxcor=20, ftol=1e-13, gtol=1e-6))
Af = r1.x[:9].reshape(3, 3)
print("final", r1.nit, r1.message, f"{time.time() - t0:.0f}s")
for k, t, f, A in hist:
    print(f"  eval {k:4d} {t:6.0f}s  |A - A_final| {np.abs(A - Af).max():.4f}  nll - final {f - r1.fun:.4f}")
