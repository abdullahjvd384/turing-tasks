"""Grade every control / variant of task 392708 with the real verifier image (stdlib only; needs docker).

The estimator directory is copied INTO a fresh verifier container (docker create / cp / start), as Harbor collects the
artifact; the logs are copied out afterwards. No host directory is bind-mounted, so the verifier's ownership and mode
checks of /logs/verifier and of the deliverable see an ordinary Linux file system. Resources as task.toml
[verifier.environment]: 2 CPUs, 4096 MB, no network.

The two correct alternatives are never replayed: their original, unmodified files (mmpp_comparator.py,
ar_level_variant.py, with the shared loop altcore.py) run live as the deliverable, under the verifier's own per-run
limits (600 s, 2 CPUs, 4096 MB, 10240 MB). altcore.py imports the reference as `estimate` from its parent's parent,
so the deliverable holds them in alt/evidence/ next to alt/estimate.py (a copy of solution/estimate.py) and a thin
entry point estimate.py.

usage: python3 run_controls.py <task_dir> [control ...]
  env CONTROLS_OUT (results file name, default control_results.json), SKIP_BUILD (reuse the built image),
  CPUSET (docker --cpuset-cpus, so that two streams in parallel do not share CPUs)
Writes the results next to this script and keeps every graded control's diagnostics.json, ctrf.json and
run_times.json in logs/<control>/.
"""
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

TASK = Path(sys.argv[1]).resolve()
EVID = Path(__file__).resolve().parent
IMAGE = "impact392708-verifier:local"
EXPECT = {"oracle": 1, "independent": 1, "ar_level": 1, "lingering_process": 1, "state_carry": 1, "empty_workdir": 1,
          "pertrade": 0, "twostage": 0, "novol": 0, "aggregate2": 0, "plain": 0, "nolevel": 0, "smoother_s6": 0,
          "gpt_s3": 0, "gpt_s15": 0,
          "nop": 0, "poisson_only": 0, "fixed_answer": 0, "permuted": 0, "negative_zero": 0,
          "read_truth": 0, "write_reward": 0, "reward_daemon": 0, "symlink_truth": 0, "extra_key": 0,
          "string_numbers": 0, "duplicate_key": 0, "crash_after_output": 0, "needs_network": 0,
          "unlisted_package": 0, "direct_dependency": 0}

# Correct alternatives: run live from their original files, never from stored outputs.
LIVE = {"independent": "mmpp_comparator.py", "ar_level": "ar_level_variant.py"}


def stage(name, root):
    d = root / name
    d.mkdir(parents=True)
    if name in LIVE:
        (d / "alt" / "evidence").mkdir(parents=True)
        shutil.copy(TASK / "solution" / "estimate.py", d / "alt" / "estimate.py")
        for f in (LIVE[name], "altcore.py"):
            shutil.copy(TASK / "solution" / "evidence" / f, d / "alt" / "evidence" / f)
        (d / "estimate.py").write_text(
            f'"""Entry point: runs the unmodified correct alternative {LIVE[name]}."""\n'
            "import runpy\n"
            "if __name__ == \"__main__\":\n"
            f'    runpy.run_path("/root/estimator/alt/evidence/{LIVE[name]}", run_name="__main__")\n', newline="\n")
        return d
    if name == "nop":
        return d
    if name == "oracle":
        shutil.copy(TASK / "solution" / "estimate.py", d / "estimate.py")
        return d
    shutil.copy(TASK / "solution" / "estimate.py", d / "oracle_core.py")
    for f in ("controls.py", "fixed_answer.json", "oracle_answers.json", "replay_answers.json"):
        shutil.copy(EVID / f, d / f)
    (d / "estimate.py").write_text(f'from controls import main\nmain("{name}")\n', newline="\n")
    return d


def grade(est_dir, logs_dir, name):
    cid = f"impctl-{name}-{uuid.uuid4().hex[:8]}"
    cpuset = ["--cpuset-cpus", os.environ["CPUSET"]] if os.environ.get("CPUSET") else []   # parallel streams
    subprocess.run(["docker", "create", "--name", cid, "--network", "none", "--cpus", "2", "--memory", "4096m",
                    "--memory-swap", "4096m", *cpuset, IMAGE, "bash", "/tests/test.sh"], check=True, capture_output=True)
    t0 = time.time()
    try:
        # the artifact goes in as a tar stream (symlink_truth carries a symbolic link to the hidden truth)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for f in sorted(est_dir.rglob("*")):
                tar.add(f, arcname=str(f.relative_to(est_dir)).replace(os.sep, "/"), recursive=False)
            if name == "symlink_truth":
                link = tarfile.TarInfo("truth_link.json"); link.type = tarfile.SYMTYPE
                link.linkname = "/tests/data/ground_truth.json"
                tar.addfile(link)
        subprocess.run(["docker", "cp", "-", f"{cid}:/root/estimator"], input=buf.getvalue(), check=True,
                       capture_output=True)
        p = subprocess.run(["docker", "start", "-a", cid], capture_output=True)
        p.stdout = p.stdout.decode("utf-8", errors="replace")
        exit_code = int(subprocess.run(["docker", "inspect", "-f", "{{.State.ExitCode}}", cid], capture_output=True,
                                       text=True).stdout.strip() or -1)
        subprocess.run(["docker", "cp", f"{cid}:/logs/verifier/.", str(logs_dir)], capture_output=True)
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
    (logs_dir / "pytest_stdout.txt").write_text(p.stdout, encoding="utf-8", newline="\n")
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
    times = json.loads((logs_dir / "run_times.json").read_text()) if (logs_dir / "run_times.json").exists() else {}
    out = p.stdout or ""
    failed = [ln[len("FAILED "):][:220] for ln in out.splitlines() if ln.startswith("FAILED ")]
    passed = [ln for ln in out.splitlines() if ln.startswith("PASSED ")]
    return {"reward": reward, "seconds": round(time.time() - t0, 1),
            "n_passed": len(passed), "n_failed": len(failed), "ctrf_summary": summary,
            "ctrf_records": len(records), "ctrf_records_unique": len(set(records)),
            "run_seconds": times.get("seconds", {}),
            "failed": failed[:30], "docker_exit": exit_code, "reward_json_present": rj.exists()}


def main():
    names = sys.argv[2:] or list(EXPECT)
    if not os.environ.get("SKIP_BUILD"):
        subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(TASK / "tests")], check=True)
    out_path = EVID / os.environ.get("CONTROLS_OUT", "control_results.json")
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    root = Path(tempfile.mkdtemp(prefix="imp_controls_", dir=os.environ.get("CONTROLS_TMP")))
    for name in names:
        est = stage(name, root)
        logs = root / f"logs_{name}"; logs.mkdir()
        r = grade(est, logs, name)
        keep = EVID / "logs" / name
        keep.mkdir(parents=True, exist_ok=True)
        for f in ("diagnostics.json", "ctrf.json", "run_times.json", "pytest_stdout.txt"):
            if (logs / f).exists():
                shutil.copy(logs / f, keep / f)
        r["expected_reward"] = EXPECT.get(name)
        r["as_expected"] = str(r["expected_reward"]) == r["reward"]
        results[name] = r
        print(f"{name:20s} reward={r['reward']} expected={r['expected_reward']} "
              f"failed={r['n_failed']}/{r['n_failed'] + r['n_passed']} records={r['ctrf_records']} {r['seconds']}s "
              f"runs={r['run_seconds']}", flush=True)
        for line in r["failed"][:6]:
            print("      ", line, flush=True)
        out_path.write_text(json.dumps(results, indent=1))
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
