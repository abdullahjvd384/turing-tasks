"""Grade every control/variant of task 404510 with the real verifier image (stdlib only; needs docker).

usage: python3 run_controls.py <task_dir> [control ...]
Run inside WSL (final_validation.sh B1 / B2 / B call it). Writes $CONTROLS_OUT (default control_results.json) next to
this script (dev/task-404510/evidence/, never uploaded) and keeps every graded control's diagnostics.json, ctrf.json and
pytest stdout in logs/final/controls/<name>/.
Environment: SKIP_BUILD=1 reuses the built image (a parallel stream), CONTROLS_TMP = staging directory (keep it on the
Linux file system, e.g. $HOME/mat-controls, so that the symlink control and the verifier's chown work).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TASK = Path(sys.argv[1]).resolve()
EVID = Path(__file__).resolve().parent
IMAGE = "mat-verifier:local"
N_CHECKS = 40           # 4 session checks + 6 hidden datasets x 6 checks (tests/test_state.py)
EXPECT = {"oracle": 1, "independent": 1, "exact_variant": 1, "lingering_process": 1, "state_carry": 1, "empty_workdir": 1,
          "naive": 0, "thinned": 0, "nolevel": 0, "smoother_w2": 0, "smoother_w20": 0, "highcut": 0,
          "nop": 0, "poisson_only": 0, "fixed_answer": 0, "permuted": 0, "negative_zero": 0,
          "read_truth": 0, "write_reward": 0, "reward_daemon": 0, "symlink_truth": 0, "extra_key": 0,
          "string_numbers": 0, "duplicate_key": 0, "crash_after_output": 0, "needs_network": 0,
          "unlisted_package": 0, "direct_dependency": 0}


# Correct alternatives: never replayed. Their original files run live under the verifier's limits. Each file imports
# the reference as `estimate` from its parent's parent, so the deliverable holds them in alt/ next to a thin entry point.
LIVE = {"independent": "independent.py", "exact_variant": "exact_variant.py"}


def _live_source(fname):
    """The shipped copy (solution/evidence/) if it exists, otherwise the development copy next to this script."""
    for p in (TASK / "solution" / "evidence" / fname, EVID / fname):
        if p.is_file():
            return p
    raise SystemExit(f"correct alternative {fname} not found in {TASK / 'solution' / 'evidence'} or {EVID}")


def stage(name, root):
    d = root / name
    d.mkdir(parents=True)
    if name in LIVE:
        src = _live_source(LIVE[name])
        (d / "alt" / "evidence").mkdir(parents=True)
        shutil.copy(TASK / "solution" / "estimate.py", d / "alt" / "estimate.py")
        shutil.copy(src, d / "alt" / "evidence" / LIVE[name])
        (d / "estimate.py").write_text(
            f'"""Entry point: runs the unmodified correct alternative {LIVE[name]}."""\n'
            "import runpy\n"
            "# spawned chain workers re-import this file; they must not rerun the program\n"
            'if __name__ == "__main__":\n'
            f'    runpy.run_path("/root/estimator/alt/evidence/{LIVE[name]}", run_name="__main__")\n')
        return d
    if name == "nop":
        return d
    if name == "oracle":
        shutil.copy(TASK / "solution" / "estimate.py", d / "estimate.py")
        return d
    shutil.copy(TASK / "solution" / "estimate.py", d / "oracle_core.py")
    for f in ("controls.py", "fixed_answer.json", "oracle_answers.json", "replay_answers.json"):
        if not (EVID / f).is_file():
            raise SystemExit(f"{EVID / f} missing: run collect_answers.py first")
        shutil.copy(EVID / f, d / f)
    (d / "estimate.py").write_text(f'from controls import main\nmain("{name}")\n')
    if name == "symlink_truth":
        (d / "truth_link.json").symlink_to("/tests/data/ground_truth.json")
        (d / "truth_data").symlink_to("/tests/data")
    return d


def grade(est_dir, logs_dir):
    # same resources as task.toml [verifier.environment]: 2 CPUs, 4096 MB
    cmd = ["docker", "run", "--rm", "--network", "none", "--cpus", "2", "--memory", "4096m", "--memory-swap", "4096m",
           "-v", f"{est_dir}:/root/estimator:ro", "-v", f"{logs_dir}:/logs/verifier",
           IMAGE, "bash", "/tests/test.sh"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    # Same precedence as Harbor: reward.json if present, otherwise reward.txt.
    rj, rt = logs_dir / "reward.json", logs_dir / "reward.txt"
    if rj.exists():
        try:
            reward = str(int(float(json.loads(rj.read_text()).get("reward", -1))))
        except (ValueError, OSError, AttributeError):
            reward = "invalid reward.json"
    elif rt.exists():
        reward = rt.read_text().strip()
    else:
        reward = "missing"
    ctrf = json.loads((logs_dir / "ctrf.json").read_text()) if (logs_dir / "ctrf.json").exists() else {}
    summary = ctrf.get("results", {}).get("summary", {})
    records = [t.get("name") for t in ctrf.get("results", {}).get("tests", [])]
    # pytest -rA short summary: one line per test, with the dataset and the violated quantity
    failed = [ln[len("FAILED "):][:220] for ln in p.stdout.splitlines() if ln.startswith("FAILED ")]
    passed = [ln for ln in p.stdout.splitlines() if ln.startswith("PASSED ")]
    return {"reward": reward, "seconds": round(time.time() - t0, 1),
            "n_passed": len(passed), "n_failed": len(failed), "ctrf_summary": summary,
            "ctrf_records": len(records), "ctrf_records_unique": len(set(records)),
            "ctrf_records_expected": N_CHECKS,
            "failed": failed[:40], "docker_exit": p.returncode,
            "reward_json_present": rj.exists()}, p.stdout + p.stderr


def main():
    names = sys.argv[2:] or [n for n in EXPECT if n != "oracle"]   # the oracle: final_validation.sh A (five runs)
    unknown = [n for n in names if n not in EXPECT]
    if unknown:
        raise SystemExit(f"unknown control(s): {unknown}")
    if not os.environ.get("SKIP_BUILD"):                     # a parallel stream may reuse the built image
        subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(TASK / "tests")], check=True)
    out_path = EVID / os.environ.get("CONTROLS_OUT", "control_results.json")
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    root = Path(tempfile.mkdtemp(prefix="mat_controls_", dir=os.environ.get("CONTROLS_TMP")))
    for name in names:
        est = stage(name, root)
        logs = root / f"logs_{name}"; logs.mkdir()
        logs.chmod(0o777)                         # Harbor creates the log directory world-writable
        r, stdout = grade(est, logs)
        keep = EVID / "logs" / "final" / "controls" / name     # the intermediate values of every graded control
        keep.mkdir(parents=True, exist_ok=True)
        for f in ("diagnostics.json", "ctrf.json"):
            if (logs / f).exists():
                shutil.copy(logs / f, keep / f)
        (keep / "pytest_stdout.txt").write_text(stdout)
        r["expected_reward"] = EXPECT.get(name)
        r["as_expected"] = str(r["expected_reward"]) == r["reward"]
        results[name] = r
        print(f"{name:18s} reward={r['reward']} expected={r['expected_reward']} "
              f"failed={r['n_failed']}/{r['n_failed'] + r['n_passed']} ctrf={r['ctrf_records_unique']}/{N_CHECKS} "
              f"{r['seconds']}s", flush=True)
        for line in r["failed"][:6]:
            print("      ", line, flush=True)
        out_path.write_text(json.dumps(results, indent=1))
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
