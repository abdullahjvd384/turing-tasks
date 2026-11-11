"""Run the kill-fast bench jobs in parallel (12 at once)."""
import subprocess, sys, os
from concurrent.futures import ThreadPoolExecutor
PY = r"..\..\..\.venv\Scripts\python.exe"
jobs = []
for b in ["b1", "b2", "b3", "b4"]:
    jobs.append((f"{b}_ref0", [PY, "ref.py", "--data-dir", f"data/{b}", "--output", f"out/{b}_ref0.json"]))
    jobs.append((f"{b}_ref1", [PY, "ref.py", "--data-dir", f"data/{b}", "--output", f"out/{b}_ref1.json", "--seed", "1"]))
    jobs.append((f"{b}_v393492", [PY, "v393492.py", "--data-dir", f"data/{b}", "--output", f"out/{b}_v393492.json"]))
    for m in ["none", "const", "react", "notimeout"]:
        jobs.append((f"{b}_{m}", [PY, "ref.py", "--data-dir", f"data/{b}", "--output", f"out/{b}_{m}.json", "--mode", m]))
    jobs.append((f"{b}_nolevel", [PY, "ref.py", "--data-dir", f"data/{b}", "--output", f"out/{b}_nolevel.json", "--nolevel"]))
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1", MKL_NUM_THREADS="1")
def run(j):
    name, cmd = j
    if os.path.exists(f"out/{name}.json"):
        return name, 0
    with open(f"out/{name}.log", "w") as fh:
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    print(name, r.returncode, flush=True)
    return name, r.returncode
with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 12) as ex:
    list(ex.map(run, jobs))
