"""Run estimators from estimators.py on the six shipped hidden sites (local, outside Docker) and append
their errors to real_hidden_runs.jsonl. The verifier-image results of the same estimators are in
control_results.json; this is the quick local view with the actual numbers.

usage: python real_hidden.py EST[,EST...]
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import tempfile
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import estimators as V  # noqa: E402

DATA = HERE.parents[2] / "tasks" / "task-381775" / "tests" / "data"
TRUTH = json.loads((DATA / "ground_truth.json").read_text())
OUT = HERE / "real_hidden_runs.jsonl"


class _CpuClock:                       # the reference's search budget in CPU seconds (see calibrate.py)
    time = staticmethod(time.process_time)


V.E.time = _CpuClock

if __name__ == "__main__":
    for est in sys.argv[1].split(","):
        for ds in sorted(TRUTH):
            work = Path(tempfile.mkdtemp(prefix="psreal_"))
            for name in ("samples.csv", "roads.csv", "site.json"):
                shutil.copyfile(DATA / ds / f"hidden_{name}", work / name)
            x, y, v, roads, level = V.E.load(str(work))
            shutil.rmtree(work, ignore_errors=True)
            c0 = time.process_time()
            try:
                out = V.ESTIMATORS[est](x, y, v, roads, level)
            except Exception as exc:  # noqa: BLE001
                out = {"site_mean": float("nan"), "exceed_frac": float("nan"), "error": repr(exc)}
            row = dict(est=est, site=ds, n=int(x.size), cpu=round(time.process_time() - c0, 1),
                       err_mean=out["site_mean"] - TRUTH[ds]["site_mean"],
                       err_exceed=out["exceed_frac"] - TRUTH[ds]["exceed_frac"], error=out.get("error"))
            with open(OUT, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
