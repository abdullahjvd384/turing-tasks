"""Grade every control/variant of task 404444 with the real verifier image (stdlib only; needs docker).

usage: python3 run_controls.py <task_dir> [control ...]
Writes control_results.json next to this script (dev/task-<id>/evidence/, never uploaded).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

TASK = Path(sys.argv[1]).resolve()
EVID = Path(__file__).resolve().parent
IMAGE = "motiv404444-verifier:local"
EXPECT = {"oracle": 1, "independent": 1, "ar_level": 1, "exact_variant": 1, "lingering_process": 1, "state_carry": 1, "empty_workdir": 1,
          "v393534": 0, "nococ": 0, "nolevel": 0, "plugin30": 0, "plugin45": 0, "plugin60": 0, "smoother_s3": 0, "smoother_s15": 0,
          "nop": 0, "poisson_only": 0, "fixed_answer": 0, "permuted": 0, "negative_zero": 0,
          "read_truth": 0, "write_reward": 0, "reward_daemon": 0, "symlink_truth": 0, "extra_key": 0,
          "string_numbers": 0, "duplicate_key": 0, "crash_after_output": 0, "needs_network": 0,
          "unlisted_package": 0, "direct_dependency": 1, "site_bypass": 0, "isolated_bypass": 0, "guard_strip": 0,
          "ensurepip_wheel": 0}


# Correct alternatives: never replayed (L2 review of #404444, 2026-11-10: "the three positive alternative-control rewards
# were obtained by replaying precomputed dataset-keyed answers"). Each runs LIVE from its original, unmodified file under
# every limit of the verifier. The files import the reference as `estimate` from their parent's parent, so the
# deliverable holds them in alt/evidence/ next to alt/estimate.py (the reference), behind a thin entry point.
LIVE = {"independent": "mmpp_comparator.py", "ar_level": "ar_level_variant.py", "exact_variant": "exact_variant.py"}


def stage(name, root):
    d = root / name
    d.mkdir(parents=True)
    if name in LIVE:
        (d / "alt" / "evidence").mkdir(parents=True)
        shutil.copy(TASK / "solution" / "estimate.py", d / "alt" / "estimate.py")
        shutil.copy(TASK / "solution" / "evidence" / LIVE[name], d / "alt" / "evidence" / LIVE[name])
        (d / "estimate.py").write_text(
            f'"""Entry point: runs the unmodified correct alternative {LIVE[name]}."""\n'
            "import runpy\n"
            f'runpy.run_path("/root/estimator/alt/evidence/{LIVE[name]}", run_name="__main__")\n')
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


def watch_runs(container, seen, stop):
    """Wall-clock time of every estimator run, observed from outside the container (docker top every 5 s; the
    verifier itself is not touched). The six runs are made one after another, each by a new process
    `python3 /root/estimator/estimate.py --data-dir ... --output ...`, so the n-th such process is the n-th dataset.
    seen: pid -> largest elapsed seconds observed (a lower bound, at most 5 s below the true run time)."""
    while not stop.is_set():
        p = subprocess.run(["docker", "top", container, "-eo", "pid,etimes,args"], capture_output=True, text=True)
        for ln in p.stdout.splitlines()[1:]:
            parts = ln.split(None, 2)
            if len(parts) == 3 and "/root/estimator/estimate.py" in parts[2] and "--output" in parts[2]:
                seen[parts[0]] = max(seen.get(parts[0], 0), int(parts[1]))
        stop.wait(5)


def grade(est_dir, logs_dir, name=""):
    # same resources as task.toml [verifier.environment]: 2 CPUs, 4096 MB
    container = f"motiv404444_{name}_{os.getpid()}"
    cmd = ["docker", "run", "--rm", "--name", container, "--network", "none", "--cpus", "2", "--memory", "4096m",
           "--memory-swap", "4096m", "-v", f"{est_dir}:/root/estimator:ro", "-v", f"{logs_dir}:/logs/verifier",
           IMAGE, "bash", "/tests/test.sh"]
    seen, stop = {}, threading.Event()
    watcher = threading.Thread(target=watch_runs, args=(container, seen, stop), daemon=True)
    t0 = time.time()
    watcher.start()
    p = subprocess.run(cmd, capture_output=True, text=True)
    stop.set(); watcher.join()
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
    records = ctrf.get("results", {}).get("tests", [])
    names = [t.get("name") for t in records]
    diag_path = logs_dir / "diagnostics.json"
    errors = {}
    if diag_path.exists():
        for ds, rec in json.loads(diag_path.read_text()).items():
            e = rec.get("abs_error")
            errors[ds] = [round(e["response_matrix_max"], 4), round(e["spectral_radius"], 4),
                          round(e["response_fraction_max"], 4)] if e else rec.get("contract")
    # pytest -rA short summary: one line per test, with the dataset and the violated quantity
    failed = [ln[len("FAILED "):][:220] for ln in p.stdout.splitlines() if ln.startswith("FAILED ")]
    passed = [ln for ln in p.stdout.splitlines() if ln.startswith("PASSED ")]
    return {"reward": reward, "seconds": round(time.time() - t0, 1),
            "n_passed": len(passed), "n_failed": len(failed), "ctrf_summary": summary,
            "failed": failed[:30], "docker_exit": p.returncode,
            "reward_json_present": rj.exists(),
            "ctrf_records": len(records), "ctrf_unique_names": len(set(names)),
            "ctrf_retries": sum(int(t.get("retries", 0) or 0) for t in records),
            "abs_errors_A_rho_f": errors,
            "run_seconds_observed": [seen[k] for k in sorted(seen, key=int)]}


def main():
    names = sys.argv[2:] or list(EXPECT)
    if not os.environ.get("SKIP_BUILD"):                     # a parallel stream may reuse the built image
        subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(TASK / "tests")], check=True)
    out_path = EVID / os.environ.get("CONTROLS_OUT", "control_results.json")
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    root = Path(tempfile.mkdtemp(prefix="motiv_controls_", dir=os.environ.get("CONTROLS_TMP")))
    for name in names:
        est = stage(name, root)
        logs = root / f"logs_{name}"; logs.mkdir()
        logs.chmod(0o777)                         # Harbor creates the log directory world-writable
        r = grade(est, logs, name)
        r["expected_reward"] = EXPECT.get(name)
        # None = informational control (a milder mistake that may pass on some datasets)
        r["as_expected"] = r["expected_reward"] is None or str(r["expected_reward"]) == r["reward"]
        results[name] = r
        print(f"{name:14s} reward={r['reward']} expected={r['expected_reward']} "
              f"failed={r['n_failed']}/{r['n_failed'] + r['n_passed']} {r['seconds']}s "
              f"ctrf={r['ctrf_records']}/{r['ctrf_unique_names']} runs={r['run_seconds_observed']}", flush=True)
        for line in r["failed"][:6]:
            print("      ", line, flush=True)
        out_path.write_text(json.dumps(results, indent=1))
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
