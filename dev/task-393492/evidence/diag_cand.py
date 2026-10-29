"""Reference (solution/estimate.py) on fresh realisations (k = 1) of a candidate hidden_5 specification."""
import os, sys, json
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", "..", "..", "tasks", "task-393492"))
sys.path.insert(0, os.path.join(TASK, "tests")); sys.path.insert(0, os.path.join(TASK, "solution"))
import numpy as np
import generate_data as G, estimate as E
CAND = {
    "D": dict(seed=655, b=1.00, alpha=0.40, n=0.80, c=0.004, p=1.20, mr=2.5, rec=7000),
    "E": dict(seed=665, b=1.00, alpha=0.45, n=0.80, c=0.003, p=1.20, mr=2.6, rec=7000),
}
name, k = sys.argv[1], int(sys.argv[2])
G.SPECS["cand"] = CAND[name]
csv, net, truth, info = G.make("cand", seed=CAND[name]["seed"] + 1000 * k)
cat = np.array([[float(x) for x in l.split(",")] for l in csv.strip().splitlines()[1:]])
n, f, extra = E.estimate(cat[:, 0], cat[:, 1], net["days"], net["triggering_magnitude"], net["recording_magnitude"],
                         verbose=True)
print(json.dumps(dict(candidate=name, k=k, n=n, f=f, err_n=n - truth["branching_ratio"],
                      err_f=f - truth["background_fraction"], **extra)), flush=True)
