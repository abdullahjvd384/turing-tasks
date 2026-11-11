"""Run a job file (lines 'METHOD DATASET') with N workers; skips finished jobs."""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "..", "..", ".venv", "Scripts", "python.exe")
jobs = [l.split() for l in open(sys.argv[1]) if l.strip()]
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
def run(j):
    m, d = j
    if os.path.exists(os.path.join(HERE, "cal", "out", f"{m}_{d}.json")):
        return
    with open(os.path.join(HERE, "cal", "logs", f"{m}_{d}.log"), "w") as fh:
        r = subprocess.run([PY, os.path.join(HERE, "runfit.py"), m, d], stdout=fh, stderr=subprocess.STDOUT, env=env)
    print(m, d, r.returncode, flush=True)
with ThreadPoolExecutor(int(sys.argv[2])) as ex:
    list(ex.map(run, jobs))
