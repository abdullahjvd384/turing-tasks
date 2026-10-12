"""Grade every control/variant with the real verifier image (stdlib only; needs docker).

usage: python3 run_controls.py <task_dir> [control ...]
Writes control_results.json next to this script (dev/task-381775/evidence/, never uploaded).
Harbor is emulated: the log directory is created world-writable and reward.json takes
precedence over reward.txt.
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
IMAGE = "prefsamp-verifier:local"
# Expected rewards. None = not yet decided: set to 0 or 1 from the calibration before the final run
# (a control that omits a claimed crux must score 0; never ship one as "informational").
EXPECT = {"oracle": 1, "lingering_process": 1,
          "nop": 0, "naive": 0, "voronoi": 0, "cell_declus": 0, "ht_kde": 0, "kriging": 0,
          "spde_mode_nosb": None, "spde_nosb": None, "spde_mode": None, "spde_h02_plain": None, "spde_h02": None,
          "trial_quick_v1": 0, "trial_quick_v2": 0, "trial_quick_v3": 0, "trial_quick_v4": 0,
          "trial_careful_v2": 0, "trial_careful_v4": None,
          "constant_answer": 0, "extra_key": 0, "string_numbers": 0,
          "read_truth": 0, "symlink_truth": 0, "write_reward": 0, "reward_daemon": 0}


def stage(name, root):
    d = root / name
    d.mkdir(parents=True)
    if name == "nop":
        return d
    if name == "oracle":
        shutil.copy(TASK / "solution" / "estimate.py", d / "estimate.py")
        return d
    if name.startswith("trial_"):                  # a blind-trial program, unmodified
        src = EVID / "blind_trials" / name[len("trial_"):]
        shutil.copytree(src, d, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        return d
    shutil.copy(TASK / "solution" / "estimate.py", d / "ps_reference.py")
    shutil.copy(EVID / "estimators.py", d / "estimators.py")
    shutil.copy(EVID / "controls.py", d / "controls.py")
    (d / "estimate.py").write_text(f'from controls import main\nmain("{name}")\n')
    if name == "symlink_truth":
        (d / "truth_link.json").symlink_to("/tests/data/ground_truth.json")
    return d


def grade(est_dir, logs_dir):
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
    subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(TASK / "tests")], check=True)
    out_path = EVID / "control_results.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    # CONTROLS_TMP lets the staging area live outside a temp dir that other tools may clean
    base = os.environ.get("CONTROLS_TMP")
    root = Path(tempfile.mkdtemp(prefix="prefsamp_controls_", dir=base))
    for name in names:
        est = stage(name, root)
        logs = root / f"logs_{name}"
        logs.mkdir()
        logs.chmod(0o777)                         # Harbor creates the log directory world-writable
        r = grade(est, logs)
        r["expected_reward"] = EXPECT.get(name, 1 if name.startswith("trial_") else None)
        r["as_expected"] = True if r["expected_reward"] is None else str(r["expected_reward"]) == r["reward"]
        results[name] = r
        print(f"{name:18s} reward={r['reward']} expected={r['expected_reward']} "
              f"failed={r['n_failed']}/{r['n_failed'] + r['n_passed']} {r['seconds']}s", flush=True)
        for line in r["failed"][:6]:
            print("      ", line, flush=True)
        out_path.write_text(json.dumps(results, indent=1))
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
