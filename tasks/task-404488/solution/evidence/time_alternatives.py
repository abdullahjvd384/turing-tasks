"""How long do the correct alternatives take under the verifier's limits? Run as root in the verifier image with the
solution mounted at /sol: python3 /sol/evidence/time_alternatives.py <exact|independent|reference> <dataset, e.g. hidden_4>
Prints the wall-clock time, the sweeps completed and the errors against the truth. Only a timing probe: no graded result."""
import json
import os
import shutil
import sys
import tempfile
import time

t00 = time.time()
sys.path.insert(0, "/sol/evidence")
sys.path.insert(0, "/sol")
sys.dont_write_bytecode = True
which, ds = sys.argv[1], sys.argv[2]
tmp = tempfile.mkdtemp()
for f in os.listdir(f"/tests/data/{ds}"):
    shutil.copy(f"/tests/data/{ds}/{f}", os.path.join(tmp, f.replace("hidden_", "")))
truth = json.load(open("/tests/data/ground_truth.json"))[ds]
t0 = time.time()
if which == "exact":
    import exact_variant as X
    est, r = X.R.estimate(tmp, seed=X.SEED)
elif which == "reference":
    import estimate as X
    est, r = X.estimate(tmp)
else:
    import independent as X
    est, r = X.estimate(tmp)
V, C = est["salience_variance"], est["salience_correlation"]
print(json.dumps({"method": which, "dataset": ds, "seconds": round(time.time() - t00, 1),
                  "fit_seconds": round(time.time() - t0, 1), "sweeps_done": r.get("sweeps_done"),
                  "V": V, "V_true": truth["salience_variance"],
                  "relV": [round((V[k] - truth["salience_variance"][k]) / truth["salience_variance"][k], 4) for k in range(2)],
                  "corr": C, "corr_true": round(truth["salience_correlation"], 4)}), flush=True)
