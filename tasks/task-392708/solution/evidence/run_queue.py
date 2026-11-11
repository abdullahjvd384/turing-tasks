"""Job runner for the fits of #392708 (stdlib only). Every stored estimate comes from here.

jobs file: one job per line, `<tag> <data_dir> <method> [args...]`; method `ref` runs solution/estimate.py, `ctl` runs
control_sem.py with the remaining args, `alt:<file>` runs an alternative estimator from solution/evidence/, `gpt` runs smoother_gpt.py (GPT-6's
pooled level smoother as ported for #393492; its matrix is reported as the reaction matrix, alpha = 0.5). The
SHA-256 of <data_dir>/trades.csv is taken before the fit; results go to <out_dir>/<tag>.json with the estimate, the
hash, the command and the wall time. Existing results are skipped. Threads of BLAS / numba are pinned to 1.

usage: python run_queue.py JOBS OUT_DIR [--workers 2]
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TASK = ROOT / "tasks" / "task-392708"
PY = sys.executable


def command(method, data, out, extra):
    if method == "ref":
        return [PY, str(TASK / "solution" / "estimate.py"), "--data-dir", data, "--output", out]
    if method == "ctl":
        return [PY, str(HERE / "control_sem.py"), data, out] + extra
    if method == "gpt":
        return [PY, str(HERE / "smoother_gpt.py"), "--data-dir", data, "--output", out] + extra
    if method.startswith("alt:"):
        return [PY, str(TASK / "solution" / "evidence" / method[4:]), "--data-dir", data, "--output", out] + extra
    raise ValueError(method)


def run(job, out_dir):
    tag, data, method, *extra = job.split()
    dest = out_dir / f"{tag}.json"
    if dest.exists():
        return tag, "skip"
    sha = hashlib.sha256((Path(data) / "trades.csv").read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out.json")
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
        cmd = command(method, data, out, extra)
        t0 = time.time()
        for attempt in range(3):           # OneDrive sync can make a read fail once
            p = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if p.returncode == 0:
                break
        secs = round(time.time() - t0, 1)
        if p.returncode != 0:
            (out_dir / f"{tag}.err").write_text(p.stderr[-4000:], encoding="utf-8")
            return tag, f"FAILED {p.returncode}"
        est = json.loads(Path(out).read_text())
        if method == "gpt":              # GPT-6's program has no values: its matrix, the midpoint exponent
            est = {"reaction_matrix": est["branching_matrix"], "impact_exponent": 0.5,
                   "endogenous_fraction": est["endogenous_fraction"]}
    rec = {"tag": tag, "data": data, "method": method, "args": extra, "sha256": sha, "seconds": secs, "estimate": est}
    dest.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return tag, f"{secs}s"


def main():
    jobs = [ln.strip() for ln in Path(sys.argv[1]).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    out_dir = Path(sys.argv[2]); out_dir.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 2
    with ThreadPoolExecutor(workers) as ex:
        for tag, status in ex.map(lambda j: run(j, out_dir), jobs):
            print(time.strftime("%H:%M:%S"), tag, status, flush=True)
    print("QUEUE DONE", flush=True)


if __name__ == "__main__":
    main()
