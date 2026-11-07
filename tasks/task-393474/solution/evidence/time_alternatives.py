"""How long do the correct alternatives take under the verifier's limits? Run as root in the verifier image with the
solution mounted at /sol: python3 /ev/time_alternatives.py <exact|independent> <dataset, e.g. hidden_4> [sweeps]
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
sweeps = int(sys.argv[3]) if len(sys.argv) > 3 else None
tmp = tempfile.mkdtemp()
for f in os.listdir(f"/tests/data/{ds}"):
    shutil.copy(f"/tests/data/{ds}/{f}", os.path.join(tmp, f.replace("hidden_", "")))
truth = json.load(open("/tests/data/ground_truth.json"))[ds]
t0 = time.time()
if which == "exact":
    import exact_variant as X
    est = X.R.fit(tmp, sweeps=sweeps or 700, seed=7)
    V, done = float(est["V"]), est.get("sweeps_done")
else:
    import mmpp_comparator as X
    est = X.fit(tmp)
    V, done = float(est["salience_variance"]), "600 (no guard)"
print(json.dumps({"method": which, "dataset": ds, "seconds": round(time.time() - t00, 1), "fit_seconds": round(time.time() - t0, 1),
                  "sweeps_done": done, "V": round(V, 4), "V_true": round(truth["salience_variance"], 4),
                  "relV": round((V - truth["salience_variance"]) / truth["salience_variance"], 4)}), flush=True)
