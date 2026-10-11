"""Kill test, rough field: agents' actual programs (CLI, 600 s limit) + current reference on short-range sites."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, subprocess, sys, tempfile, time
import numpy as np
sys.path.insert(0, "../provenance")
import generate_data as G
PY = "C:/Users/abdul/ps_trials/venv/Scripts/python.exe"
PROGS = {"quick_v1": "blind_trials/quick_v1", "quick_v2": "blind_trials/quick_v2", "careful_v1": "blind_trials/careful_v1",
         "reference": "../../../tasks/task-381775/solution"}
phi, n, r0, r1 = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
only = sys.argv[5].split(",") if len(sys.argv) > 5 else list(PROGS)
for rep in range(r0, r1):
    sp = dict(G.SPECS["hidden/hidden_1"]); sp["seed"] = [sp["seed"], 99000 + rep]; sp.update(phi=phi, n_target=n)
    sim = G.simulate(sp)
    d = tempfile.mkdtemp(prefix="rough_")
    G.write(d, sim)
    row = dict(phi=phi, n=int(sim["x"].size), rep=rep)
    for k in only:
        t = time.time()
        try:
            env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
            subprocess.run([PY, f"{PROGS[k]}/estimate.py", "--data-dir", d, "--output", f"{d}/{k}.json"],
                           capture_output=True, timeout=600, env=env)
            o = json.load(open(f"{d}/{k}.json"))
            row[k] = round(o["site_mean"] - sim["truth"], 4)
            if "exceed_frac" in o:
                row[k + "_ex"] = round(o["exceed_frac"] - sim["exceed"], 4)
        except subprocess.TimeoutExpired:
            row[k] = "TIMEOUT"
        except Exception as exc:  # noqa: BLE001
            row[k] = f"ERR {exc!r}"[:60]
        row[k + "_s"] = round(time.time() - t)
    print(json.dumps(row), flush=True)
