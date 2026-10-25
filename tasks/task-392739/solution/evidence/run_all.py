"""Run methods on datasets in parallel outside the verifier (one single-threaded process per job).

usage: python run_all.py <workers> <method,method,...> [dataset ...]
  datasets default to every development and hidden dataset of the task; each job is run_method.py <method> <dir>,
  and its record goes to fits_<method>.jsonl next to this script (make_answers.py merges them)."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]


def job(method, d):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", FITS_OUT=str(HERE / f"fits_{method}.jsonl"))
    p = subprocess.run([sys.executable, str(HERE / "run_method.py"), method, str(d)], env=env,
                       capture_output=True, text=True)
    tail = (p.stdout.strip().splitlines() or [""])[-1] if p.returncode == 0 else p.stderr.strip()[-600:]
    print(f"{method:16s} {d.name:10s} exit={p.returncode} {tail}", flush=True)


def main():
    workers, methods = int(sys.argv[1]), sys.argv[2].split(",")
    names = sys.argv[3:]
    dirs = sorted((TASK / "environment" / "data").glob("dataset_*")) + sorted((TASK / "tests" / "data").glob("hidden_*"))
    if names:
        dirs = [d for d in dirs if d.name in names]
    jobs = [(m, d) for m in methods for d in dirs]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda a: job(*a), jobs))


if __name__ == "__main__":
    main()
