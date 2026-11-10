"""Convergence diagnostic: one long reference chain; prints the law moments in windows of 100 sweeps."""
import json, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tasks", "task-404488", "solution"))
import numpy as np
import estimate as E
data, sweeps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
r = E.fit(data, sweeps=sweeps, time_budget=1e9)
tr = np.asarray(r["trace_law"])
truth = json.load(open(os.path.join(data, "truth.json")))
with open(out, "w") as fh:
    fh.write(f"truth V {truth['salience_variance']} corr {truth['salience_correlation']}  seconds {r['seconds']}\n")
    for k in range(0, len(tr), 100):
        w = tr[k:k + 100].mean(0)
        fh.write(f"sweeps {k:4d}-{k + 99:4d}: Vc {w[0]:.3f} Vh {w[1]:.3f} corr {w[2]:.3f}\n")
print(open(out).read())
