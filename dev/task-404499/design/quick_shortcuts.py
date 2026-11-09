"""Fast bar shortcuts (INAR, smoother + INAR) on one fresh realisation of each hidden spec (seed + 100000 * 1)."""
import os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-404499")
sys.path.insert(0, os.path.join(TASK, "tests")); sys.path.insert(0, os.path.join(TASK, "solution", "evidence"))
import generate_data as gd, shortcuts as SC
for name, spec in gd.SPECS.items():
    if not name.startswith("hidden"):
        continue
    sim = gd.simulate(spec, np.random.default_rng(spec["seed"] + 100000))
    tr = gd.truth_record(spec, sim); At = np.array(tr["branching_matrix"])
    for meth, fn in (("inar", lambda: SC.inar(sim["counts"], sim["mask"])),
                     ("sm_inar5", lambda: SC.smoother_inar(sim["counts"], sim["mask"], 5.0)),
                     ("sm_inar15", lambda: SC.smoother_inar(sim["counts"], sim["mask"], 15.0))):
        o = fn(); A = np.array(o["branching_matrix"])
        print(f"{name} {meth:9s} dA {np.abs(A - At).max():.3f} drho {max(abs(np.linalg.eigvals(A))) - tr['spectral_radius']:+.3f} df {np.abs(np.array(o['endogenous_fraction']) - tr['endogenous_fraction']).max():.3f}", flush=True)
