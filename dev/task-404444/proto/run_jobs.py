"""Run a job file (one shell command per line) with N workers; skips jobs whose output exists.
usage: python run_jobs.py JOBS N   (each line: <output-json> <command...>)"""
import subprocess, sys, os, time, shlex
from concurrent.futures import ThreadPoolExecutor
jobs = [l.split(None, 1) for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           NUMBA_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
def run(j):
    out, cmd = j
    if os.path.exists(out):
        return
    t = time.time()
    argv = shlex.split(cmd)
    if argv[0].endswith("python.exe") or argv[0] in ("python", "python3", "PY"):
        argv[0] = sys.executable
    r = subprocess.run(argv, env=env, capture_output=True, text=True)
    with open(sys.argv[1] + ".log", "a") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} rc={r.returncode} {time.time()-t:.0f}s {out}\n{r.stderr[-800:] if r.returncode else ''}")
with ThreadPoolExecutor(int(sys.argv[2])) as ex:
    list(ex.map(run, jobs))
