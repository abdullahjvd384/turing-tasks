"""Trajectory of the reference on a fresh realisation of the hidden_5 specification (k = 1): is the miss slow mixing?"""
import os, sys, json
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", "..", "..", "tasks", "task-393492"))
sys.path.insert(0, os.path.join(TASK, "tests")); sys.path.insert(0, os.path.join(TASK, "solution"))
import numpy as np
import generate_data as G, estimate as E
k = int(sys.argv[1]) if len(sys.argv) > 1 else 1
it = int(sys.argv[2]) if len(sys.argv) > 2 else 400
spec = G.SPECS["hidden_5"]
csv, net, truth, info = G.make("hidden_5", seed=spec["seed"] + 1000 * k)
cat = np.array([[float(x) for x in l.split(",")] for l in csv.strip().splitlines()[1:]])
print("truth", truth, flush=True)
n, f, extra = E.estimate(cat[:, 0], cat[:, 1], net["days"], net["triggering_magnitude"], net["recording_magnitude"],
                         verbose=True)
print(json.dumps(dict(n=n, f=f, err_n=n - truth["branching_ratio"], err_f=f - truth["background_fraction"], **extra)), flush=True)
