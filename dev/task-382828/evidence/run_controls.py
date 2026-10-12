"""Grade every control/variant with the real verifier image (stdlib only; needs docker).

usage: python3 run_controls.py <task_dir> [control ...]
       python3 run_controls.py <task_dir> <label>=<estimator dir> [...]
Writes control_results.json next to this script (dev/task-<id>/evidence/, never uploaded).
The second form grades any estimator directory (for example a blind-trial program) with the same
image and writes trial_verifier_results.json.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TASK = Path(sys.argv[1]).resolve()
EVID = Path(__file__).resolve().parent
IMAGE = "tf-verifier:local"
# Every control has a definite expected reward: no model that does not resolve the change of the
# scatter shape along the whole line-width axis may pass, alone or combined with other mistakes.
EXPECT = {"oracle": 1, "mix_alt": 1, "mix_cz_exact": 1, "lingering_process": 1,
          "mix_graded": 0, "mix_coarse": 0, "mix_linear": 0, "linear_careless": 0, "const_mix": 0,
          "fixed_shape": 0, "const_scatter": 0, "typical_careful": 0, "fixed_cz_exact": 0,
          "mix_res010": 0, "observed_quantiles": 0, "trial_quick_v4": 0, "trial_careful_v4": 0,
          "trial_quick_v5a": 0, "trial_careful_v5a": 0,
          "naive_ols": 0, "inverse_regression": 0, "fixed_answer": 0, "nop": 0,
          "read_truth": 0, "symlink_truth": 0, "write_reward": 0, "reward_daemon": 0,
          "extra_key": 0, "string_numbers": 0, "flat_quantiles": 0, "missing_quantiles": 0, "two_rows": 0}
# blind-trial programs written for the first v5 build (same instruction), submitted unchanged
TRIAL_DIRS = {"trial_quick_v5a": EVID / "blind_trials" / "quick_v5a_partial",
              "trial_careful_v5a": EVID / "blind_trials" / "careful_v5a_partial"}
# blind-trial programs written for v4, run unchanged as controls (staged as <name>.py)
TRIAL_PROGRAMS = {"trial_quick_v4": EVID / "blind_trials" / "quick_v4" / "estimate.py",
                  "trial_careful_v4": EVID / "blind_trials" / "careful_v4_partial" / "estimate.py"}


def stage(name, root, src=None):
    d = root / name
    if src is not None:                                   # an estimator directory as submitted
        shutil.copytree(src, d, ignore=shutil.ignore_patterns("__pycache__", ".numba*"))
        return d
    d.mkdir(parents=True)
    if name == "nop":
        return d
    if name == "oracle":
        shutil.copy(TASK / "solution" / "estimate.py", d / "estimate.py")
        return d
    if name in TRIAL_DIRS:
        for f in TRIAL_DIRS[name].glob("*.py"):
            shutil.copy(f, d / f.name)
        return d
    shutil.copy(TASK / "solution" / "estimate.py", d / "oracle_core.py")
    shutil.copy(EVID / "controls.py", d / "controls.py")
    shutil.copy(EVID / "variants.py", d / "variants.py")
    (d / "estimate.py").write_text(f'from controls import main\nmain("{name}")\n')
    if name in TRIAL_PROGRAMS:
        shutil.copy(TRIAL_PROGRAMS[name], d / f"{name}.py")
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
    subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(TASK / "tests")], check=True)
    trials = any("=" in n for n in names)
    out_path = EVID / ("trial_verifier_results.json" if trials else "control_results.json")
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    root = Path(tempfile.mkdtemp(prefix="tf_controls_"))
    for name in names:
        src = None
        if "=" in name:
            name, src = name.split("=", 1)
        est = stage(name, root, src)
        logs = root / f"logs_{name}"; logs.mkdir()
        logs.chmod(0o777)                         # Harbor creates the log directory world-writable
        r = grade(est, logs)
        # names outside EXPECT are crux-free combinations (variants.GRID): they must score 0
        if src is None:
            r["expected_reward"] = EXPECT.get(name, 0)
            r["as_expected"] = str(r["expected_reward"]) == r["reward"]
        results[name] = r
        print(f"{name:18s} reward={r['reward']} expected={r.get('expected_reward', '-')} "
              f"failed={r['n_failed']}/{r['n_failed'] + r['n_passed']} {r['seconds']}s", flush=True)
        for line in r["failed"][:6]:
            print("      ", line, flush=True)
        out_path.write_text(json.dumps(results, indent=1))
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
