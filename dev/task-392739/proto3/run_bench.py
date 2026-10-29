"""Run one program on bench datasets; append {method, dataset, rho, truth, error, seconds} to results.jsonl.

usage: python run_bench.py <method name> <program.py> <bench dir> <b1,b2,...> [extra args...]
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

name, prog, bench, sets = sys.argv[1], os.path.abspath(sys.argv[2]), Path(sys.argv[3]).resolve(), sys.argv[4].split(",")
extra = sys.argv[5:]
truth = json.loads((bench / "truth.json").read_text())
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
for s in sets:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.json"
        t0 = time.time()
        p = subprocess.run([sys.executable, prog, "--data-dir", str(bench / s), "--output", str(out)] + extra,
                           cwd=tmp, env=env, capture_output=True, text=True)
        sec = round(time.time() - t0, 1)
        ans = json.loads(out.read_text()) if out.exists() else {}
        rho = ans.get("reproduction_number")
    rec = {"method": name, "dataset": s, "rho": rho, "truth": truth[s],
           "error": None if rho is None else round(rho - truth[s], 4), "seconds": sec}
    if "infectiousness_variance" in ans:
        rec["vnu"] = round(ans["infectiousness_variance"], 3)
    if p.returncode:
        rec["stderr"] = p.stderr[-400:]
    with open(bench / "results.jsonl", "a", newline="\n") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
