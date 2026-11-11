"""Job queue: each line of a jobs file is `tag data_dir out_json method [option]`; runs W jobs at once.

method: ref (solution/estimate.py with mode/level from option: full|lastprint|linear|merge2|nolevel|smooth:W),
v393492 (#393492's estimate.py unchanged), alt_a / alt_b (solution/evidence/alternatives.py).
Skips jobs whose out_json exists. usage: python runq.py jobs.txt W
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
WORKER = os.path.join(HERE, "runfit.py")

jobs = [ln.split() for ln in open(sys.argv[1]) if ln.strip() and not ln.startswith("#")]
W = int(sys.argv[2])
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1",
           NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1")
running = []
todo = [j for j in jobs if not os.path.exists(j[2])]
print(f"{len(todo)} jobs to run", flush=True)
while todo or running:
    while todo and len(running) < W:
        j = todo.pop(0)
        os.makedirs(os.path.dirname(j[2]), exist_ok=True)
        log = open(j[2] + ".log", "w")
        p = subprocess.Popen([PY, WORKER] + j[1:], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=HERE)
        running.append((p, j, time.time(), log))
    for r in list(running):
        if r[0].poll() is not None:
            r[3].close()
            print(f"done {r[1][0]} rc={r[0].returncode} {time.time() - r[2]:.0f}s", flush=True)
            running.remove(r)
    time.sleep(2)
print("ALL DONE", flush=True)
