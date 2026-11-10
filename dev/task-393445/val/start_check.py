"""Diagnostic: start the reference at the TRUE (c, gamma, beta) of a realisation; does beta stay there?
usage: python start_check.py FOLDER [BETA0]   (BETA0 overrides the starting beta)"""
import json
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-393445" / "solution"))
import estimate as e  # noqa: E402

d = sys.argv[1]
tr = json.load(open(os.path.join(d, "truth.json")))
b0 = float(sys.argv[2]) if len(sys.argv) > 2 else tr["latency_exponent"]
f = e.run(d, init=(tr["kernel"]["c"], tr["kernel"]["gamma"], b0))
print(Path(d).name, "start beta %.2f -> beta %.3f (true %.2f) V %.3f / %.3f" % (b0, f["beta"], tr["latency_exponent"], f["V"], tr["salience_variance"]), flush=True)
