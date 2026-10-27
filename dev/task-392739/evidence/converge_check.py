"""Reference objective at the generating parameters versus the fitted objective (convergence ledger)."""
import json, os, sys, shutil, tempfile, re, glob
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
TASK = r"C:\Users\abdul\OneDrive\Desktop\Turing-tasks\tasks\task-392739"
sys.path.insert(0, os.path.join(TASK, "solution")); sys.path.insert(0, os.path.join(TASK, "tests"))
import estimate as R, generate_data as G
truth = json.load(open(os.path.join(TASK, "tests", "data", "ground_truth.json")))
for name, seed, alpha, Q, h, d, mu, sigma, W, delta, n in G.SPECS:
    if not name.startswith("hidden"):
        continue
    alpha, Q, h, d, mu = map(lambda a: np.array(a, float), (alpha, Q, h, d, mu))
    K = len(h)
    tmp = tempfile.mkdtemp()
    for f in ("followup.csv", "marker.csv", "design.json"):
        shutil.copyfile(os.path.join(TASK, "tests", "data", name, "hidden_" + f), os.path.join(tmp, f))
    D, levels = R.load(tmp); shutil.rmtree(tmp, ignore_errors=True)
    th = R.pack(alpha, Q, h, d, mu, sigma)
    obj_truth = R.Likelihood(D, K).negloglik(th)
    fitted = None
    for lf in glob.glob(os.path.join("logs", "fits_v4_%s.log" % name)):
        m = re.findall(r"nll=([-\d.]+)", open(lf).read())
        if m:
            fitted = float(m[-1])
    print(f"{name}: objective at truth {obj_truth:.2f}; fitted {fitted}; fitted - truth = {None if fitted is None else round(fitted - obj_truth, 2)}", flush=True)
