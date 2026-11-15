"""Run a job file with N parallel workers. Each line: METHOD DATA_DIR OUT_JSON. Jobs whose OUT_JSON exists are skipped.
usage: run_queue.py JOBS_FILE N_WORKERS        (logs to <jobs>.log, one process per job, BLAS pinned to 1 thread)"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
jobs_file, nw = Path(sys.argv[1]), int(sys.argv[2])
jobs = [ln.split() for ln in jobs_file.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
todo = [j for j in jobs if not Path(j[2]).exists()]
lock = threading.Lock()
log = open(str(jobs_file) + ".log", "a", encoding="utf-8")
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1",
           PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
fails = []


def worker():
    while True:
        with lock:
            if not todo:
                return
            m, d, o = todo.pop(0)
        Path(o).parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        errf = open(o + ".err", "w", encoding="utf-8")
        r = subprocess.run([PY, str(HERE / "runfit.py"), m, d, o], env=env, stdout=errf, stderr=errf)
        errf.close()
        with lock:
            msg = f"{time.strftime('%H:%M:%S')} {'OK ' if r.returncode == 0 else 'FAIL'} {m} {d} {time.time() - t0:.0f}s"
            if r.returncode:
                fails.append(msg)
            print(msg, flush=True); log.write(msg + "\n"); log.flush()


print(f"{len(todo)} of {len(jobs)} jobs to run with {nw} workers", flush=True)
th = [threading.Thread(target=worker) for _ in range(nw)]
for t in th:
    t.start()
for t in th:
    t.join()
print(f"done; {len(fails)} failed", flush=True)
sys.exit(1 if fails else 0)
