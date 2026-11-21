"""Grade every control/variant of task 381775 with the real verifier image (stdlib only; needs docker).

usage: python3 run_controls.py <task_dir> [control ...]
Reads the stored answers from <task_dir>/solution/evidence/ and writes control_results.json there (shipped
evidence); this harness itself lives in dev/task-381775/evidence/ (never uploaded).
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
HERE = Path(__file__).resolve().parent                  # controls.py
EVID = TASK / "solution" / "evidence"                     # stored answers and control_results.json
IMAGE = os.environ.get("VERIFIER_IMAGE", "charting381775-verifier:local")
# Correct methods and isolation probes must score 1; everything else 0 (every replay control not listed in
# POSITIVE is a crux-omitting science control).
POSITIVE = {"oracle", "independent", "fine_variant", "lingering_process", "state_carry", "empty_workdir"}
NEGATIVE = {"naive", "iid_delay", "busy_start", "nolevel", "smoother_5", "smoother_15", "smoother_45",
            "nop", "poisson_only", "fixed_answer", "permuted", "negative_zero",
            "read_truth", "write_reward", "reward_daemon", "symlink_truth", "extra_key",
            "string_numbers", "duplicate_key", "crash_after_output", "needs_network",
            "unlisted_package", "direct_dependency"}
EXPECT = {n: 1 for n in POSITIVE}
EXPECT.update({n: 0 for n in NEGATIVE})
try:                                                   # every stored replay method is graded too
    EXPECT.update({n: EXPECT.get(n, 0) for n in json.loads((EVID / "replay_answers.json").read_text())})
except (OSError, ValueError):
    pass


def stage(name, root):
    d = root / name
    d.mkdir(parents=True)
    if name == "nop":
        return d
    if name == "oracle":
        shutil.copy(TASK / "solution" / "estimate.py", d / "estimate.py")
        return d
    shutil.copy(TASK / "solution" / "estimate.py", d / "oracle_core.py")
    shutil.copy(HERE / "controls.py", d / "controls.py")
    for f in ("fixed_answer.json", "oracle_answers.json", "replay_answers.json"):
        shutil.copy(EVID / f, d / f)
    (d / "estimate.py").write_text(f'from controls import main\nmain("{name}")\n')
    if name == "symlink_truth":
        (d / "truth_link.json").symlink_to("/tests/data/ground_truth.json")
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
    # pytest -rA short summary: one line per test, with the dataset and the violated quantity
    failed = [ln[len("FAILED "):][:220] for ln in p.stdout.splitlines() if ln.startswith("FAILED ")]
    passed = [ln for ln in p.stdout.splitlines() if ln.startswith("PASSED ")]
    return {"reward": reward, "seconds": round(time.time() - t0, 1),
            "n_passed": len(passed), "n_failed": len(failed), "ctrf_summary": summary,
            "failed": failed[:30], "docker_exit": p.returncode,
            "reward_json_present": rj.exists()}


def main():
    names = sys.argv[2:] or list(EXPECT)
    if not os.environ.get("SKIP_BUILD"):                     # a parallel stream may reuse the built image
        subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(TASK / "tests")], check=True)
    out_path = EVID / os.environ.get("CONTROLS_OUT", "control_results.json")
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    root = Path(tempfile.mkdtemp(prefix="charting_controls_", dir=os.environ.get("CONTROLS_TMP")))
    for name in names:
        est = stage(name, root)
        logs = root / f"logs_{name}"; logs.mkdir()
        logs.chmod(0o777)                         # Harbor creates the log directory world-writable
        r = grade(est, logs)
        r["expected_reward"] = EXPECT.get(name, 0)
        # None = informational control (a milder mistake that may pass on some datasets)
        r["as_expected"] = r["expected_reward"] is None or str(r["expected_reward"]) == r["reward"]
        results[name] = r
        print(f"{name:14s} reward={r['reward']} expected={r['expected_reward']} "
              f"failed={r['n_failed']}/{r['n_failed'] + r['n_passed']} {r['seconds']}s", flush=True)
        for line in r["failed"][:6]:
            print("      ", line, flush=True)
        out_path.write_text(json.dumps(results, indent=1))
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
