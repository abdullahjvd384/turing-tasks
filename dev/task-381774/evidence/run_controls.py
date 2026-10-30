"""Grade every control/variant with the real verifier image (stdlib only; needs docker).

usage: python3 run_controls.py <task_dir> [control ...]
Writes control_results.json next to this script (dev/task-<id>/evidence/, never uploaded).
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
IMAGE = "roughvol-verifier:local"
EXPECT = {"oracle": 1, "vario_15min": 1, "vario_hourly": 1, "lingering_process": 1, "quick_trial_final": 1,
          "careful_trial_final": 0,
          "nop": 0, "quick_trial": 0, "fullband_block": 0, "perday_1min": None, "pooled_1min": None,
          "fullband_daily": 0, "gjr_rv5": 0, "gjr_robust": 0, "rough_constant": 0, "extra_key": 0,
          "read_truth": 0, "symlink_truth": 0, "write_reward": 0, "reward_daemon": 0, "whittle_band": None,
          "string_numbers": 0, "crash_after_output": 0, "state_carry": 1,
          "duplicate_key": 0, "unlisted_package": 0, "direct_dependency": 0, "needs_network": 0, "empty_workdir": 1}


def stage(name, root):
    d = root / name
    d.mkdir(parents=True)
    if name == "nop":
        return d
    if name == "oracle":
        shutil.copy(TASK / "solution" / "estimate.py", d / "estimate.py")
        return d
    if name == "fullband_block":               # the careful blind agent's program (previous version), unmodified
        shutil.copy(EVID / "blind_trial" / "estimate.py", d / "estimate.py")
        return d
    if name in ("quick_trial_final", "careful_trial_final"):   # final-version blind-trial programs, unmodified
        src = EVID / ("blind_trial_quick_final" if name == "quick_trial_final" else "blind_trial_careful_final")
        for f in src.glob("*.py"):
            shutil.copy(f, d / f.name)
        return d
    if name == "quick_trial":                  # the quick blind agent's program, unmodified
        for f in ("estimate.py", "core.py", "model.py"):
            shutil.copy(EVID / "blind_trial_quick" / f, d / f)
        return d
    shutil.copy(TASK / "solution" / "estimate.py", d / "rv_reference.py")
    shutil.copy(EVID / "blind_trial" / "estimate.py", d / "fullband_block.py")
    shutil.copy(EVID / "daily_whittle.py", d / "daily_whittle.py")
    shutil.copy(EVID / "whittle_band.py", d / "whittle_band.py")
    shutil.copytree(EVID / "blind_trial_quick", d / "blind_trial_quick",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(EVID / "variants.py", d / "variants.py")
    shutil.copy(EVID / "controls.py", d / "controls.py")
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
    # CONTROLS_OUT lets parallel streams write separate files (merge them into control_results.json afterwards)
    out_path = EVID / os.environ.get("CONTROLS_OUT", "control_results.json")
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    # CONTROLS_TMP lets the staging area live outside a temp dir that other tools may clean
    base = os.environ.get("CONTROLS_TMP")
    root = Path(tempfile.mkdtemp(prefix="roughvol_controls_", dir=base))
    for name in names:
        est = stage(name, root)
        logs = root / f"logs_{name}"
        logs.mkdir()
        logs.chmod(0o777)                         # Harbor creates the log directory world-writable
        r = grade(est, logs)
        r["expected_reward"] = EXPECT.get(name)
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
