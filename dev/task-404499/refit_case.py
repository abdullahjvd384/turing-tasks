"""Re-run the shipped reference on one calibration realisation (convergence check)."""
import json, os, sys, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "tasks", "task-404499")
sys.path.insert(0, os.path.join(TASK, "tests")); sys.path.insert(0, os.path.join(TASK, "solution"))
import estimate as ref, generate_data as gd
name, r = sys.argv[1], int(sys.argv[2])
spec = gd.SPECS[name]; sim = gd.simulate(spec, np.random.default_rng(spec["seed"] + 100000 * r))
tr = gd.truth_record(spec, sim); t0 = time.time()
est, diag = ref.estimate(sim["counts"], sim["mask"], t0 + ref.TIME_GUARD)
A = np.array(est["branching_matrix"]); At = np.array(tr["branching_matrix"])
print(name, r, "%.0fs" % (time.time() - t0), "dA %.3f drho %+.3f df %.3f" % (np.abs(A - At).max(), max(abs(np.linalg.eigvals(A))) - tr["spectral_radius"], np.abs(np.array(est["endogenous_fraction"]) - tr["endogenous_fraction"]).max()), diag)
print(np.round(A - At, 3).tolist())
