"""Run one method on one dataset folder (trades.csv, record.csv) and write its answer JSON (+ diag, seconds).
usage: runfit.py METHOD DATA_DIR OUT_JSON
METHOD: ref | shared | firstgen | nobursts | noinherit | nolevel | indep | alt_ar | alt_mmpp | smoother_s3 | smoother_s15
"""
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "tasks", "task-380007")
sys.path.insert(0, os.path.join(TASK, "solution"))
sys.path.insert(0, os.path.join(TASK, "solution", "evidence"))
sys.path.insert(0, HERE)

method, data, out = sys.argv[1:4]
t0 = time.time()
if method.startswith("smoother_"):
    import smoother_gpt as S
    S.FIX_SMOOTH = {"smoother_s3": 3.0, "smoother_s15": 15.0}[method]
    S.FIX_PRIOR = 2.0
    ans, _ = S.run(data)
    ans = {"response_matrix": ans["branching_matrix"], "damping": 1.0, "endogenous_fraction": ans["endogenous_fraction"]}
    diag = {}
else:
    import estimate as ref
    sys.modules["ref_core"] = ref
    import quick_eval as Q
    if method in ("alt_ar", "alt_mmpp"):
        import alternatives as alt
        est, diag = alt.fit(data, method[4:])
    else:
        kw = {"ref": {}, "shared": dict(fert="shared"), "firstgen": dict(fert="firstgen"),
              "nobursts": dict(bursts=False), "noinherit": dict(inherit=False),
              "nolevel": dict(level_model=Q.FlatLevel), "indep": dict(level_model=Q.IndepLevel)}[method]
        est, diag = ref.fit(data, **kw)
    ans = ref.answer(est)
rec = dict(ans, method=method, data=os.path.abspath(data), seconds=round(time.time() - t0, 1), diag=diag)
tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
    json.dump(rec, fh, indent=1)
os.replace(tmp, out)
print(method, data, rec["seconds"], "s")
