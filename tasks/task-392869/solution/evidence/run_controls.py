"""Grade every control of task 392869 (followon-print-reflexivity) with the real verifier image (stdlib only; needs docker).

usage: python3 run_controls.py <task_dir> [control ...]
Writes CONTROLS_OUT (default control_results.json) next to this script.

The two correct alternatives run LIVE in the verifier, exactly like a submission (never by replay):
  alt_mmpp  alternatives.py --level mmpp (Markov-modulated level with free states and transitions)
  alt_ar    alternatives.py --level ar   (log-AR(1) level on the full grid)
Their estimator directory holds estimate.py (a wrapper calling alternatives.main("<level>")), alternatives.py and
ref_core.py (a copy of solution/estimate.py, whose role sampler and kernel code they import); stage() below
builds it. The negative science controls are graded by replay of estimates
computed once outside the verifier (controls.py, replay_answers.json).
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
IMAGE = os.environ.get("VERIFIER_IMAGE", "followon392869-verifier:local")
LIVE_ALTERNATIVES = {"alt_mmpp": "mmpp", "alt_ar": "ar"}
# Correct methods and isolation probes must score 1; everything else 0 (every replay control is a
# crux-omitting science control).
# direct_dependency (dateutil, a dependency the instruction permits) must score 1 as well.
POSITIVE = {"oracle", "alt_mmpp", "alt_ar", "lingering_process", "state_carry", "empty_workdir", "direct_dependency"}
NEGATIVE = {"pooled", "followzero", "nolevel", "noburst", "noinherit", "smoother_s3", "smoother_s15",
            "nop", "poisson_only", "fixed_answer", "permuted", "negative_zero",
            "read_truth", "write_reward", "reward_daemon", "symlink_truth", "extra_key",
            "string_numbers", "duplicate_key", "crash_after_output", "needs_network",
            "unlisted_package", "site_bypass", "isolated_bypass", "guard_strip", "ensurepip_wheel"}
EXPECT = {n: 1 for n in POSITIVE}
EXPECT.update({n: 0 for n in NEGATIVE})
try:                                                   # every stored replay method is graded too (all negative)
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
    if name in LIVE_ALTERNATIVES:
        shutil.copy(TASK / "solution" / "estimate.py", d / "ref_core.py")
        shutil.copy(EVID / "alternatives.py", d / "alternatives.py")
        (d / "estimate.py").write_text(
            "import os, sys\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport alternatives\n\n"
            f'alternatives.main("{LIVE_ALTERNATIVES[name]}")\n')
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
    # pytest -rA short summary: one line per test, with the dataset and the violated quantity
    failed = [ln[len("FAILED "):][:220] for ln in p.stdout.splitlines() if ln.startswith("FAILED ")]
    passed = [ln for ln in p.stdout.splitlines() if ln.startswith("PASSED ")]
    diag = {}
    if (logs_dir / "diagnostics.json").exists():
        try:
            diag = json.loads((logs_dir / "diagnostics.json").read_text())
        except ValueError:
            diag = {}
    return {"reward": reward, "seconds": round(time.time() - t0, 1),
            "n_passed": len(passed), "n_failed": len(failed), "ctrf_summary": summary,
            "failed": failed[:30], "docker_exit": p.returncode,
            "reward_json_present": rj.exists(), "diagnostics": diag}


def main():
    names = sys.argv[2:] or list(EXPECT)
    if not os.environ.get("SKIP_BUILD"):                     # a parallel stream may reuse the built image
        subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(TASK / "tests")], check=True)
    out_path = EVID / os.environ.get("CONTROLS_OUT", "control_results.json")
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    root = Path(tempfile.mkdtemp(prefix="followon_controls_", dir=os.environ.get("CONTROLS_TMP")))
    for name in names:
        est = stage(name, root)
        logs = root / f"logs_{name}"; logs.mkdir()
        logs.chmod(0o777)                         # Harbor creates the log directory world-writable
        r = grade(est, logs)
        r["expected_reward"] = EXPECT.get(name, 0)
        try:
            replayed = set(json.loads((EVID / "replay_answers.json").read_text()))
        except (OSError, ValueError):
            replayed = set()
        r["graded"] = "replay" if name in replayed else "live"
        r["as_expected"] = str(r["expected_reward"]) == r["reward"]
        results[name] = r
        print(f"{name:18s} reward={r['reward']} expected={r['expected_reward']} "
              f"failed={r['n_failed']}/{r['n_failed'] + r['n_passed']} {r['seconds']}s ({r['graded']})", flush=True)
        for line in r["failed"][:6]:
            print("      ", line, flush=True)
        out_path.write_text(json.dumps(results, indent=1))
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
