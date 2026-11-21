"""Grade every control of task 381775 (remediation-audit-cascades) with the real verifier image (stdlib only;
needs docker).

The estimator directory is copied INTO a fresh verifier container (docker create / cp / start), as Harbor collects the
artifact; the logs are copied out afterwards. No host directory is bind-mounted, so the verifier's ownership and mode
checks of /logs/verifier and of the deliverable see an ordinary Linux file system. Resources as task.toml
[verifier.environment]: 2 CPUs, 4096 MB, no network.

The two correct alternatives and the sensitivity check run LIVE in the verifier, exactly like a submission (never by
replay):
  independent   grid_comparator.py (grid-proposal Metropolis-Hastings for the latent action times, log-normal jump
                laws of the level factors, 18-bin duration histogram, 400 sweeps)
  ou_level      ou_level.py (the level factors as Gaussian AR(1) chains of log L, i.e. discretised log-OU, instead
                of Markov jump chains with a free jump law)
  fine_variant  fine_variant.py (sensitivity check: the reference with 30-s, 61-point level factors, 15 proposals)
Each is self-contained: its estimator directory holds only that file, installed as estimate.py. The negative
science controls are graded by replay of estimates computed once outside the verifier (controls.py,
replay_answers.json).

usage: python run_controls.py <task_dir> [control ...]          (no names: every control in EXPECT)
  env VERIFIER_IMAGE  image (default remed381775-verifier:local)
      SKIP_BUILD      reuse the built image (otherwise docker build -q tests/ first)
      CONTROLS_OUT    results file next to this script (default control_results.json); read, updated, rewritten
      CPUSETS         parallel streams, one per CPU set, separated by ';' (e.g. "0,1;2,3;4,5"): controls are taken
                      from one queue, each stream runs its containers with --cpuset-cpus <set>. The verifier pins
                      every run to the first two CPUs it may use, so two containers without disjoint sets would
                      share two cores. CPUSET (one set) is accepted as well. Default: one stream, no cpuset.
      CONTROLS_TMP    parent of the staging directory
      CONTROLS_LOGS   where each graded control's diagnostics.json, run_times.json, ctrf.json and pytest output are kept
                      (<CONTROLS_LOGS>/<control>/; default logs/ next to this script)
"""
import io
import json
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path

TASK = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
EVID = Path(__file__).resolve().parent                 # this harness (dev/task-381775/evidence, not uploaded)
SOLEV = TASK / "solution" / "evidence"                 # stored answers and results (uploaded)
IMAGE = os.environ.get("VERIFIER_IMAGE", "remed381775-verifier:local")
LIVE_ALTERNATIVES = {"independent": "grid_comparator.py", "ou_level": "ou_level.py", "fine_variant": "fine_variant.py"}
try:                                                   # the negative science controls: every method stored by
    REPLAY = tuple(json.loads((SOLEV / "replay_answers.json").read_text()))   # collect_answers.py (approximations
except (OSError, ValueError):                          # that pass every file are stored apart and never graded)
    REPLAY = ()
# Correct methods, the permitted direct dependency and the isolation probes must score 1; everything else 0.
POSITIVE = ("oracle", "independent", "ou_level", "fine_variant", "lingering_process", "state_carry", "empty_workdir", "direct_dependency")
NEGATIVE = REPLAY + ("nop", "poisson_only", "fixed_answer", "permuted", "negative_zero", "fraction_overflow",
                     "read_truth", "write_reward", "reward_daemon", "symlink_truth", "extra_key", "string_numbers",
                     "duplicate_key", "crash_after_output", "needs_network", "unlisted_package", "site_bypass",
                     "isolated_bypass", "guard_strip", "ensurepip_wheel")
EXPECT = {n: 1 for n in POSITIVE}
EXPECT.update({n: 0 for n in NEGATIVE})
try:                                                   # every stored replay method is graded too (all negative)
    EXPECT.update({n: EXPECT.get(n, 0) for n in json.loads((SOLEV / "replay_answers.json").read_text())})
except (OSError, ValueError):
    pass
LOCK = threading.Lock()


def stage(name, root):
    d = root / name
    d.mkdir(parents=True)
    if name == "nop":
        return d
    if name == "oracle":
        shutil.copy(TASK / "solution" / "estimate.py", d / "estimate.py")
        return d
    if name in LIVE_ALTERNATIVES:
        shutil.copy(TASK / "solution" / "evidence" / LIVE_ALTERNATIVES[name], d / "estimate.py")
        return d
    shutil.copy(TASK / "solution" / "estimate.py", d / "oracle_core.py")
    shutil.copy(EVID / "controls.py", d / "controls.py")
    for f in ("fixed_answer.json", "oracle_answers.json", "replay_answers.json"):
        shutil.copy(SOLEV / f, d / f)
    (d / "estimate.py").write_text(f'from controls import main\nmain("{name}")\n', newline="\n")
    return d


def grade(est_dir, logs_dir, name, cpuset=None):
    cid = f"remedctl-{name.replace('_', '-')}-{uuid.uuid4().hex[:8]}"
    extra = ["--cpuset-cpus", cpuset] if cpuset else []
    subprocess.run(["docker", "create", "--name", cid, "--network", "none", "--cpus", "2", "--memory", "4096m",
                    "--memory-swap", "4096m", *extra, IMAGE, "bash", "/tests/test.sh"], check=True, capture_output=True)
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
        stdout = p.stdout.decode("utf-8", errors="replace")
        exit_code = int(subprocess.run(["docker", "inspect", "-f", "{{.State.ExitCode}}", cid], capture_output=True,
                                       text=True).stdout.strip() or -1)
        subprocess.run(["docker", "cp", f"{cid}:/logs/verifier/.", str(logs_dir)], capture_output=True)
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
    (logs_dir / "pytest_stdout.txt").write_text(stdout, encoding="utf-8", newline="\n")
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
    # pytest -rA short summary: one line per test, with the dataset and the violated quantity
    failed = [ln[len("FAILED "):][:220] for ln in stdout.splitlines() if ln.startswith("FAILED ")]
    passed = [ln for ln in stdout.splitlines() if ln.startswith("PASSED ")]
    errors = [ln[:220] for ln in stdout.splitlines() if ln.startswith("ERROR ")]
    return {"reward": reward, "seconds": round(time.time() - t0, 1), "cpuset": cpuset,
            "n_passed": len(passed), "n_failed": len(failed), "n_errors": len(errors), "ctrf_summary": summary,
            "ctrf_records": len(records), "ctrf_records_unique": len(set(records)),
            "failed": failed[:30], "errors": errors[:10], "docker_exit": exit_code, "reward_json_present": rj.exists()}


def graded_by(name):
    try:
        replayed = set(json.loads((SOLEV / "replay_answers.json").read_text()))
    except (OSError, ValueError):
        replayed = set()
    return "replay" if name in replayed else "live"


def worker(cpuset, todo, root, out_path, results):
    while True:
        try:
            name = todo.get_nowait()
        except queue.Empty:
            return
        est = stage(name, root)
        logs = root / f"logs_{name}"; logs.mkdir()
        try:
            r = grade(est, logs, name, cpuset)
        except (subprocess.CalledProcessError, OSError) as exc:     # docker failure: recorded, never a result
            r = {"reward": f"docker error: {exc}", "seconds": 0, "cpuset": cpuset, "n_passed": 0, "n_failed": 0,
                 "n_errors": 0, "ctrf_records": 0, "failed": [], "errors": [str(getattr(exc, "stderr", ""))[:300]]}
        keep = Path(os.environ.get("CONTROLS_LOGS") or EVID / "logs") / name
        keep.mkdir(parents=True, exist_ok=True)
        for f in ("diagnostics.json", "run_times.json", "ctrf.json", "pytest_stdout.txt"):
            if (logs / f).exists():
                shutil.copy(logs / f, keep / f)
        if (logs / "run_times.json").exists():
            r["run_seconds"] = json.loads((logs / "run_times.json").read_text()).get("seconds")
        r["expected_reward"] = EXPECT.get(name, 0)
        r["graded"] = graded_by(name)
        r["as_expected"] = str(r["expected_reward"]) == r["reward"]
        with LOCK:
            results[name] = r
            out_path.write_text(json.dumps(results, indent=1), encoding="utf-8", newline="\n")
            print(f"{name:20s} reward={r['reward']} expected={r['expected_reward']} "
                  f"failed={r['n_failed']}/{r['n_failed'] + r['n_passed']} records={r['ctrf_records']} "
                  f"{r['seconds']}s ({r['graded']}, cpus {cpuset or 'any'})"
                  + ("" if r["as_expected"] else "   <-- NOT AS EXPECTED"), flush=True)
            for line in r["failed"][:6] + r["errors"][:3]:
                print("      ", line, flush=True)


def main():
    names = sys.argv[2:] or list(EXPECT)
    unknown = [n for n in names if n not in EXPECT]
    if unknown:
        sys.exit(f"unknown control(s): {unknown}")
    if not os.environ.get("SKIP_BUILD"):
        subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(TASK / "tests")], check=True)
    out_path = EVID / os.environ.get("CONTROLS_OUT", "control_results.json")
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    sets = os.environ.get("CPUSETS") or os.environ.get("CPUSET") or ""
    cpusets = [s.strip() for s in sets.split(";") if s.strip()] or [None]
    root = Path(tempfile.mkdtemp(prefix="remed_controls_", dir=os.environ.get("CONTROLS_TMP")))
    todo = queue.Queue()
    for n in names:
        todo.put(n)
    threads = [threading.Thread(target=worker, args=(c, todo, root, out_path, results)) for c in cpusets]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    shutil.rmtree(root, ignore_errors=True)
    bad = [n for n in names if not results.get(n, {}).get("as_expected")]
    print(f"{len(names) - len(bad)}/{len(names)} as expected" + (f"; NOT: {bad}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
