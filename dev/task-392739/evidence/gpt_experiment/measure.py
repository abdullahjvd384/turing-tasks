"""Run GPT's 392739 estimator (sandboxed, inside the verifier image, no network) on every hidden set
of a task and print its errors against the ground truth: A / rho / f for 392739, cascade size and
load reduction (through the reference's own formulas) for 392762.
usage (in container): python3 /x/measure.py 392739|392762"""
import importlib.util, json, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np
task = sys.argv[1]
sys.path.insert(0, "/x")
gpt = importlib.import_module(f"gpt_core_{task}")
truth = json.loads(Path("/tests/data/ground_truth.json").read_text())
names = {"392739": ("contacts.csv", "days.csv", "outages.csv"), "392762": ("stops.csv", "shifts.csv", "outages.csv")}[task]
if task == "392762":
    spec = importlib.util.spec_from_file_location("oracle", "/x/oracle_392762.py"); O = importlib.util.module_from_spec(spec); spec.loader.exec_module(O)
for ds in sorted(truth):
    d = Path(tempfile.mkdtemp()); 
    for n in names:
        shutil.copy(f"/tests/data/{ds}/hidden_{n}", d / n)
    t0 = time.time()
    ans, _ = gpt.run(str(d))
    A = np.asarray(ans["branching_matrix"]); f = np.asarray(ans["endogenous_fraction"])
    tr = truth[ds]; At = np.asarray(tr["branching_matrix"])
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    line = f"{ds}: maxdA {np.abs(A - At).max():.3f}  drho {rho - tr['spectral_radius']:+.3f}"
    if task == "392739":
        line += f"  maxdf {np.abs(f - np.asarray(tr['endogenous_fraction'])).max():.3f}"
    else:
        k, r = O.derived(np.clip(A, 0, None), O.empirical_rates(str(d)))
        line += f"  maxdK {np.abs(k - np.asarray(tr['cascade_size'])).max():.3f} (tol 0.40)  maxdR {np.abs(r - np.asarray(tr['load_reduction'])).max():.3f} (tol 0.07)"
    print(line + f"  [{time.time() - t0:.0f}s]", flush=True)
    shutil.rmtree(d, ignore_errors=True)
