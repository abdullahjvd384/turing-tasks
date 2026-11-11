"""Verifier runs on ONE artifact (the /root/estimator collected from the offline oracle run), graded by the real
verifier image exactly as run_controls.py grades a control (docker create / cp / start, no bind mounts, 2 CPUs,
4096 MB, no network).

usage: python3 verifier_runs.py <task_dir> <artifact_dir> <out_dir> RUN_NAME [RUN_NAME ...]
Writes <out_dir>/<RUN_NAME>/{result.json, diagnostics.json, ctrf.json, run_times.json, reward.txt, pytest_stdout.txt}.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

task, artifact, out, runs = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
sys.argv = [sys.argv[0], task]                       # run_controls reads the task directory from argv[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_controls as RC  # noqa: E402

for run in runs:
    logs = Path(tempfile.mkdtemp(prefix=f"split_{run}_"))
    r = RC.grade(artifact, logs, "oracle")
    keep = out / run
    keep.mkdir(parents=True, exist_ok=True)
    for f in ("diagnostics.json", "ctrf.json", "run_times.json", "reward.txt", "pytest_stdout.txt"):
        if (logs / f).exists():
            shutil.copy(logs / f, keep / f)
    (keep / "result.json").write_text(json.dumps(r, indent=1))
    print(run, json.dumps({k: r[k] for k in ("reward", "seconds", "n_passed", "n_failed", "ctrf_records",
                                             "ctrf_records_unique", "docker_exit", "reward_json_present",
                                             "run_seconds")}), flush=True)
    shutil.rmtree(logs, ignore_errors=True)
