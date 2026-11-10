"""Grade every control / alternative of task 393445 with the real verifier image (stdlib only; needs docker).

usage: python3 run_controls.py <task_dir> [control ...]
Writes control_results.json (or $CONTROLS_OUT) next to this script (dev/task-393445/evidence/, never uploaded).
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
ALT = EVID.parent / "alt"
IMAGE = "slc-verifier:local"
EXPECT = {"oracle": 1, "independent": 1, "exact_variant": 1, "lingering_process": 1, "state_carry": 1,
          "empty_workdir": 1,
          "beta0": 0, "nocm": 0, "smoother_w2": 0, "smoother_w8": 0, "beta_mid": 0,
          "nop": 0, "poisson_only": 0, "fixed_answer": 0, "permuted": 0, "negative_zero": 0,
          "read_truth": 0, "write_reward": 0, "reward_daemon": 0, "symlink_truth": 0, "extra_key": 0,
          "string_numbers": 0, "duplicate_key": 0, "crash_after_output": 0, "needs_network": 0,
          "unlisted_package": 0, "direct_dependency": 0}

# Correct alternatives: never replayed. Their original files run live under the verifier's limits, next to a copy
# of the reference (each imports it as `estimate` from its own directory) behind a thin entry point.
LIVE = {"independent": "comparator.py", "exact_variant": "exact_variant.py"}


def stage(name, root):
    d = root / name
    d.mkdir(parents=True)
    if name in LIVE:
        (d / "alt").mkdir()
        shutil.copy(TASK / "solution" / "estimate.py", d / "alt" / "estimate.py")
        shutil.copy(ALT / LIVE[name], d / "alt" / LIVE[name])
        (d / "estimate.py").write_text(
            f'"""Entry point: runs the unmodified correct alternative {LIVE[name]}."""\n'
            "import runpy\n"
            f'runpy.run_path("/root/estimator/alt/{LIVE[name]}", run_name="__main__")\n')
        return d
    if name == "nop":
        return d
    if name == "oracle":
        shutil.copy(TASK / "solution" / "estimate.py", d / "estimate.py")
        return d
    shutil.copy(TASK / "solution" / "estimate.py", d / "oracle_core.py")
    for f in ("controls.py", "fixed_answer.json", "oracle_answers.json", "replay_answers.json"):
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
    records = [t.get("name") for t in ctrf.get("results", {}).get("tests", [])]
    failed = [ln[len("FAILED "):][:220] for ln in p.stdout.splitlines() if ln.startswith("FAILED ")]
    passed = [ln for ln in p.stdout.splitlines() if ln.startswith("PASSED ")]
    return {"reward": reward, "seconds": round(time.time() - t0, 1),
            "n_passed": len(passed), "n_failed": len(failed), "ctrf_summary": summary,
            "ctrf_records": len(records), "ctrf_records_unique": len(set(records)),
            "failed": failed[:30], "docker_exit": p.returncode, "reward_json_present": rj.exists()}


def main():
    names = sys.argv[2:] or list(EXPECT)
    if not os.environ.get("SKIP_BUILD"):
        subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(TASK / "tests")], check=True)
    out_path = EVID / os.environ.get("CONTROLS_OUT", "control_results.json")
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    root = Path(tempfile.mkdtemp(prefix="slc_controls_", dir=os.environ.get("CONTROLS_TMP")))
    for name in names:
        est = stage(name, root)
        logs = root / f"logs_{name}"; logs.mkdir()
        logs.chmod(0o777)                         # Harbor creates the log directory world-writable
        r = grade(est, logs)
        if (logs / "diagnostics.json").exists():
            keep = EVID / "logs" / "final" / "alts" / name
            keep.mkdir(parents=True, exist_ok=True)
            shutil.copy(logs / "diagnostics.json", keep / "diagnostics.json")
        r["expected_reward"] = EXPECT.get(name)
        r["as_expected"] = r["expected_reward"] is None or str(r["expected_reward"]) == r["reward"]
        results[name] = r
        print(f"{name:18s} reward={r['reward']} expected={r['expected_reward']} "
              f"failed={r['n_failed']}/{r['n_failed'] + r['n_passed']} {r['seconds']}s", flush=True)
        for line in r["failed"][:6]:
            print("      ", line, flush=True)
        out_path.write_text(json.dumps(results, indent=1))
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
