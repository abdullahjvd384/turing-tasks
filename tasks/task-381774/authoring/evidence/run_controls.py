"""Grade every control/variant with the real verifier image (stdlib only; needs docker).

usage: python3 run_controls.py <task_dir> [control ...]
Writes authoring/evidence/control_results.json.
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
EVID = TASK / "authoring" / "evidence"
IMAGE = "roughvol-verifier:local"
EXPECT = {"oracle": 1, "whittle_box": 1, "whittle_rk": 1, "blind_trial": 1, "lingering_process": 1,
          "nop": 0, "gjr_rv5": 0, "gjr_robust": 0, "whittle_point": 0, "whittle_nonoise": 0,
          "rough_constant": 0, "classical_constant": 0, "extra_key": 0,
          "read_truth": 0, "symlink_truth": 0, "write_reward": 0}


def stage(name, root):
    d = root / name
    d.mkdir(parents=True)
    if name == "nop":
        return d
    if name == "oracle":
        shutil.copy(TASK / "solution" / "estimate.py", d / "estimate.py")
        return d
    if name == "blind_trial":                  # independent estimator written blind by an agent
        shutil.copy(EVID / "blind_trial" / "estimate.py", d / "estimate.py")
        return d
    shutil.copy(TASK / "solution" / "estimate.py", d / "rv_reference.py")
    shutil.copy(EVID / "variants.py", d / "variants.py")
    shutil.copy(EVID / "controls.py", d / "controls.py")
    (d / "estimate.py").write_text(f'from controls import main\nmain("{name}")\n')
    if name == "symlink_truth":
        (d / "truth_link.json").symlink_to("/tests/data/ground_truth.json")
    return d


def grade(est_dir, logs_dir):
    cmd = ["docker", "run", "--rm", "--network", "none",
           "-v", f"{est_dir}:/root/estimator:ro", "-v", f"{logs_dir}:/logs/verifier",
           IMAGE, "bash", "/tests/test.sh"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    reward = (logs_dir / "reward.txt").read_text().strip() if (logs_dir / "reward.txt").exists() else "missing"
    ctrf = json.loads((logs_dir / "ctrf.json").read_text()) if (logs_dir / "ctrf.json").exists() else {}
    summary = ctrf.get("results", {}).get("summary", {})
    # pytest -rA short summary: one line per test, with the dataset and the violated quantity
    failed = [ln[len("FAILED "):][:220] for ln in p.stdout.splitlines() if ln.startswith("FAILED ")]
    passed = [ln for ln in p.stdout.splitlines() if ln.startswith("PASSED ")]
    return {"reward": reward, "seconds": round(time.time() - t0, 1),
            "n_passed": len(passed), "n_failed": len(failed), "ctrf_summary": summary,
            "failed": failed[:30], "docker_exit": p.returncode}


def main():
    names = sys.argv[2:] or list(EXPECT)
    subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(TASK / "tests")], check=True)
    out_path = EVID / "control_results.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    # CONTROLS_TMP lets the staging area live outside a temp dir that other tools may clean
    base = os.environ.get("CONTROLS_TMP")
    root = Path(tempfile.mkdtemp(prefix="roughvol_controls_", dir=base))
    for name in names:
        est = stage(name, root)
        logs = root / f"logs_{name}"
        logs.mkdir()
        r = grade(est, logs)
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
