"""Run estimator jobs with a worker pool. usage: runq.py NWORK JOBFILE ; each line: METHOD DATASET [extra args]
METHOD: claude (v1 winner), ref (solution/estimate.py) or a path to a .py. Output out/<METHOD>__<DATASET>.json"""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
H = Path(__file__).resolve().parent; PY = str(H.parents[2] / ".venv/Scripts/python.exe")
M = {"claude": H / "claude_v100/estimate.py", "ref": H.parents[2] / "tasks/task-390027/solution/estimate.py"}
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONUTF8="1")
def run(line):
    p = line.split(); meth, ds, extra = p[0], p[1], p[2:]
    tag = meth if meth in M else Path(meth).stem
    tag += "".join("_" + e.strip("-").replace(".", "p") for e in extra)
    out = H / "out" / f"{tag}__{ds}.json"
    if out.exists(): return
    t0 = time.time()
    r = subprocess.run([PY, str(M.get(meth, meth)), "--data-dir", str(H / "data" / ds), "--output", str(out)] + extra,
                       env=env, capture_output=True, text=True)
    with open(H / "out" / "log.txt", "a") as fh:
        fh.write(f"{tag} {ds} rc={r.returncode} {time.time()-t0:.0f}s {r.stderr[-300:] if r.returncode else ''}\n")
jobs = [l.strip() for l in open(sys.argv[2]) if l.strip() and not l.startswith("#")]
with ThreadPoolExecutor(int(sys.argv[1])) as ex: list(ex.map(run, jobs))
