"""Run fit jobs in parallel, one process per job (module patches of the controls need fresh processes).

usage: python pool.py WORKERS OUT_JSONL JOB [JOB ...]     JOB = METHOD@DATA_DIR[@TAG]
Each job runs `python control_sem.py METHOD DATA_DIR OUT_JSONL TAG`; finished (tag, data) pairs already in OUT_JSONL
are skipped, so a rerun resumes. Logs per job in OUT_JSONL + '.logs/'.
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def main():
    workers, out = int(sys.argv[1]), Path(sys.argv[2]).resolve()
    jobs = []
    for spec in sys.argv[3:]:
        parts = spec.split("@")
        method, data = parts[0], parts[1]
        tag = parts[2] if len(parts) > 2 else method
        jobs.append((method, data, tag))
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line); done.add((r["tag"], r["data"]))
    todo = [j for j in jobs if (j[2], j[1].replace("\\", "/")) not in done]
    logs = Path(str(out) + ".logs"); logs.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} of {len(jobs)} jobs to run, {workers} workers", flush=True)

    def run(j):
        method, data, tag = j
        name = f"{tag}__{Path(data).name}".replace("/", "_")
        with open(logs / f"{name}.log", "w") as fh:
            rc = subprocess.run([PY, str(HERE / "control_sem.py"), method, data, str(out), tag], stdout=fh,
                                stderr=subprocess.STDOUT, env=env).returncode
        print(f"{time.strftime('%H:%M:%S')} {tag:16s} {Path(data).name:22s} exit {rc}", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(run, todo))
    print(f"{time.strftime('%H:%M:%S')} ALL DONE", flush=True)


if __name__ == "__main__":
    main()
