"""Grade every control / alternative with the real verifier image (stdlib only; needs docker).

usage: python3 run_controls.py <task_dir> [control ...]
Writes control_results.json into dev/task-404499/evidence/ (never uploaded; the shipped copy goes to
solution/evidence/).
Science controls on bars replay stored outputs (replay_answers.json, run_science_controls.py); the event-time
estimators (jitter381730, smoother_w2, smoother_w6), the oracle and the two correct alternatives run live from their
original files; exploits and isolation probes run live (controls.py).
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
EVID = Path(__file__).resolve().parent / "evidence"
SOL_EVID = TASK / "solution" / "evidence"
IMAGE = os.environ.get("VERIFIER_IMAGE", "bars404499-verifier:local")
EXPECT = {"oracle": 1, "twoexp": 1, "wide_block": 1,
          "lingering_process": 1, "state_carry": 1, "empty_workdir": 1,
          "inar": 0, "smoother_inar_w5": 0, "smoother_inar_w15": 0, "nolevel": 0, "session_level": 0,
          "jitter381730": 0, "smoother_w2": 0, "smoother_w6": 0,
          "nop": 0, "poisson_only": 0, "constant": 0, "permuted": 0,
          "read_truth": 0, "write_reward": 0, "reward_daemon": 0, "symlink_truth": 0, "extra_key": 0,
          "string_numbers": 0, "duplicate_key": 0, "crash_after_output": 0, "needs_network": 0,
          "unlisted_package": 0, "direct_dependency": 0, "negative_zero": 0}

# Correct alternatives run live from their original files; the reference sits next to them as reference_core.py.
LIVE = {"twoexp": "twoexp_comparator.py", "wide_block": "wide_block_variant.py"}


def stage(name, root):
    d = root / name
    d.mkdir(parents=True)
    if name == "nop":
        return d
    if name == "oracle":
        shutil.copy(TASK / "solution" / "estimate.py", d / "estimate.py")
        return d
    if name in LIVE:
        shutil.copy(TASK / "solution" / "estimate.py", d / "reference_core.py")
        shutil.copy(SOL_EVID / LIVE[name], d / "estimate.py")      # the alternative's own file, unmodified
        return d
    shutil.copy(SOL_EVID / "controls.py", d / "controls.py")
    if name == "jitter381730":                    # #381730's reference, unmodified, run live on jittered times
        shutil.copy(TASK.parent / "task-381730" / "solution" / "estimate.py", d / "est381730.py")
    if name.startswith("smoother_w"):             # GPT-6's event-time smoother with this task's kernel bounds
        shutil.copy(SOL_EVID / "smoother_core.py", d / "smoother_core.py")
    shutil.copy(EVID / "oracle_answers.json", d / "oracle_answers.json")
    shutil.copy(EVID / "replay_answers.json", d / "replay_answers.json")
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
    records = [t.get("name") for t in ctrf.get("results", {}).get("tests", [])]
    failed = [ln[len("FAILED "):][:220] for ln in p.stdout.splitlines() if ln.startswith("FAILED ")]
    passed = [ln for ln in p.stdout.splitlines() if ln.startswith("PASSED ")]
    return {"reward": reward, "seconds": round(time.time() - t0, 1),
            "n_passed": len(passed), "n_failed": len(failed), "ctrf_summary": summary,
            "ctrf_records": len(records), "ctrf_records_unique": len(set(records)),
            "failed": failed[:30], "docker_exit": p.returncode,
            "reward_json_present": rj.exists()}


def main():
    names = sys.argv[2:] or list(EXPECT)
    if not os.environ.get("SKIP_BUILD"):
        subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(TASK / "tests")], check=True)
    out_path = EVID / os.environ.get("CONTROLS_OUT", "control_results.json")
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    root = Path(tempfile.mkdtemp(prefix="bars_controls_", dir=os.environ.get("CONTROLS_TMP")))
    for name in names:
        est = stage(name, root)
        logs = root / f"logs_{name}"; logs.mkdir()
        logs.chmod(0o777)                         # Harbor creates the log directory world-writable
        r = grade(est, logs)
        if (logs / "diagnostics.json").exists():
            keep = EVID / "logs" / "controls" / name
            keep.mkdir(parents=True, exist_ok=True)
            shutil.copy(logs / "diagnostics.json", keep / "diagnostics.json")
        r["expected_reward"] = EXPECT.get(name)
        r["as_expected"] = str(r["expected_reward"]) == r["reward"]
        results[name] = r
        print(f"{name:18s} reward={r['reward']} expected={r['expected_reward']} "
              f"failed={r['n_failed']}/{r['n_failed'] + r['n_passed']} {r['seconds']}s", flush=True)
        for line in r["failed"][:6]:
            print("      ", line, flush=True)
        out_path.write_text(json.dumps(results, indent=1))
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
