"""Run one method on one dataset folder (trades.csv, record.csv, truth.json) and write
{"method", "data", "secs", "answer", "diag"}. usage: runfit.py METHOD DATA_DIR OUT_JSON
METHOD: ref | alt_ar | alt_mmpp | any of science_controls.METHODS. CORE env: module file used as ref_core
(default: tasks/task-392870/solution/estimate.py)."""
import importlib.util
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "tasks", "task-392870")
core = os.environ.get("CORE", os.path.join(TASK, "solution", "estimate.py"))
spec = importlib.util.spec_from_file_location("ref_core", core)
ref = importlib.util.module_from_spec(spec); sys.modules["ref_core"] = ref; spec.loader.exec_module(ref)
sys.path.insert(0, os.path.join(TASK, "solution", "evidence"))
meth, d, out = sys.argv[1:4]
t0 = time.time()
if meth == "ref":
    est, diag = ref.fit(d); ans = ref.answer(est)
elif meth in ("alt_ar", "alt_mmpp"):
    import alternatives as alt
    est, diag = alt.fit(d, meth[4:]); ans = ref.answer(est)
else:
    import science_controls as sc
    ans, diag = sc.run(meth, d)
rec = dict(method=meth, data=d.rstrip("/"), secs=round(time.time() - t0, 1), answer=ans, diag=diag)
tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
    json.dump(rec, fh, indent=1)
os.replace(tmp, out)
print(meth, d, rec["secs"])
