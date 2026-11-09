"""Run a job list in parallel, one subprocess per job (BLAS pinned to one thread).

Job line: <output.json> <command ...>   (a job whose output exists is skipped; '#' lines ignored)
usage: python run_jobs.py JOBS.txt WORKERS
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           NUMBA_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")


def run(line):
    out, *cmd = line.split()
    cmd = [sys.executable if c == "PY" else c for c in cmd]
    if Path(out).exists():
        return f"skip {out}"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out + ".log", "w") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=ENV)
    return f"{'ok ' if r.returncode == 0 else 'ERR'} {time.time() - t0:7.1f}s {out}"


if __name__ == "__main__":
    jobs = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
    with ThreadPoolExecutor(int(sys.argv[2])) as ex:
        for msg in ex.map(run, jobs):
            print(msg, flush=True)
