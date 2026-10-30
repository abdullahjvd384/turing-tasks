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
WRAPPER = """import argparse
import json

import variant_core as V

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--output", required=True)
a = ap.parse_args()
with open(a.output, "w") as fh:
    json.dump(V.estimate(a.data_dir), fh)
"""
IMAGE = os.environ.get("VERIFIER_IMAGE", "bpalarm-verifier:local")
EXPECT = {"oracle": 1, "mmpp": 1, "full_imputation": 1, "lingering_process": 1, "state_carry": 1, "empty_workdir": 1, "negative_zero": 0,
          "ignore_lockout": 0, "mask_lockout": 0, "session_level": 0, "mask_session": 0,
          "smoother_1min": 0, "smoother_1p5min": 0,
          "nop": 0, "poisson_only": 0, "fixed_answer": 0, "permuted": 0,
          "read_truth": 0, "write_reward": 0, "reward_daemon": 0, "symlink_truth": 0, "extra_key": 0,
          "string_numbers": 0, "duplicate_key": 0, "crash_after_output": 0, "needs_network": 0,
          "unlisted_package": 0, "direct_dependency": 0}


def stage(name, root):
    d = root / name
    d.mkdir(parents=True)
    if name == "nop":
        return d
    if name == "oracle":
        shutil.copy(TASK / "solution" / "estimate.py", d / "estimate.py")
        return d
    if name == "full_imputation":      # second correct alternative: outage alarms imputed as well
        shutil.copy(TASK / "solution" / "estimate.py", d / "reference_core.py")
        v = (TASK / "solution" / "evidence" / "full_imputation_variant.py").read_text()
        v = v.replace("sys.path.insert(0, str(Path(__file__).resolve().parents[1]))" + chr(10), "")
        (d / "variant_core.py").write_text(v.replace("import estimate as O", "import reference_core as O"))
        (d / "estimate.py").write_text(WRAPPER)
        return d
    shutil.copy(TASK / "solution" / "estimate.py", d / "oracle_core.py")
    shutil.copy(EVID / "controls.py", d / "controls.py")
    shutil.copy(EVID / "smoother_core.py", d / "smoother_core.py")    # GPT-6's smoother (sibling task)
    shutil.copy(EVID / "fixed_answer.json", d / "fixed_answer.json")  # reference estimate on dev dataset 1
    shutil.copy(EVID / "oracle_answers.json", d / "oracle_answers.json")  # reference estimates (exploit controls)
    mm = (TASK / "solution" / "evidence" / "mmpp_comparator.py").read_text()
    (d / "mmpp_core.py").write_text(mm.replace("import estimate as O", "import oracle_core as O"))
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
    diag = logs_dir / "diagnostics.json"     # per-dataset submitted values and errors (written by the verifier)
    try:
        diagnostics = json.loads(diag.read_text()) if diag.exists() else None
    except (ValueError, OSError):
        diagnostics = "unreadable"
    return {"reward": reward, "seconds": round(time.time() - t0, 1), "diagnostics": diagnostics,
            "n_passed": len(passed), "n_failed": len(failed), "ctrf_summary": summary,
            "failed": failed[:30], "docker_exit": p.returncode,
            "reward_json_present": rj.exists()}


def main():
    names = sys.argv[2:] or list(EXPECT)
    if not os.environ.get("SKIP_BUILD"):                     # a parallel stream may reuse the built image
        subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(TASK / "tests")], check=True)
    out_path = EVID / os.environ.get("CONTROLS_OUT", "control_results.json")
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    root = Path(tempfile.mkdtemp(prefix="bpalarm_controls_", dir=os.environ.get("CONTROLS_TMP")))
    for name in names:
        est = stage(name, root)
        logs = root / f"logs_{name}"; logs.mkdir()
        logs.chmod(0o777)                         # Harbor creates the log directory world-writable
        r = grade(est, logs)
        r["expected_reward"] = EXPECT.get(name)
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
