"""Diagnostic: which feature of hidden_2 biases the reference's beta? Simulates a variant of a specification
(offset 1 seed) and fits the reference.
usage: python variant_check.py VARIANT    VARIANT in {noburst, hivar, both, fewburst}"""
import copy
import json
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tasks" / "task-393445" / "tests"))
sys.path.insert(0, str(ROOT / "tasks" / "task-393445" / "solution"))
import estimate as e  # noqa: E402
import generate_data as g  # noqa: E402

v = sys.argv[1]
name = "hidden/dataset_2"
spec = copy.deepcopy(g.SPECS[name])
if v in ("noburst", "both"):
    spec["burst"]["p"] = 0.0
if v == "fewburst":
    spec["burst"]["p"] = 0.04
if v in ("hivar", "both"):
    spec["sal"] = dict(form="beta", a=.3)
g.SPECS["variant"] = spec
out = Path(os.environ.get("VAR_DATA", ".")) / f"var_{v}"
rec = g.one("variant", out, 1)
f = e.run(str(out))
print(v, "beta %.3f / %.2f  V %.3f / %.3f  sweeps %d sec %.0f" % (f["beta"], spec["beta"], f["V"],
      rec["salience_variance"], f["sweeps"], f["seconds"]), flush=True)
