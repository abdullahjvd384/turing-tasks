"""Grade the controls of task 404404 (signed-flow-reflexivity) with the real verifier image (stdlib only; needs docker).

The estimator directory is copied INTO a fresh verifier container (docker create / docker cp tar stream / docker start
-a), as Harbor collects the artifact; /logs/verifier is copied out afterwards with docker cp. No host directory is
bind-mounted (Windows bind mounts break the verifier's ownership and mode checks of /logs/verifier and of the
deliverable). Resources as task.toml [verifier.environment]: 2 CPUs, 4096 MB, no network.

The two correct alternatives run LIVE in the verifier, exactly like a submission (never by replay):
  alt_mmpp  alternatives.py, level mmpp
  alt_ar    alternatives.py, level ar
Their estimator directory holds estimate.py (a wrapper calling alternatives.main("<level>")), alternatives.py and
ref_core.py (a copy of solution/estimate.py, whose shared code they import); stage() below builds it. The negative
science controls are graded by replay of estimates computed once outside the verifier (controls.py,
replay_answers.json). Any other estimator directory can be graded live with --live NAME=DIR.

usage: python run_controls.py <task_dir> [control ...] [options]       (no names: every control in EXPECT)
  --out FILE        results JSON (env CONTROLS_OUT; default control_results.json). A relative name lies next to this
                    script. The file is read, updated per control and rewritten, so subsets accumulate.
  --cpuset SET      one stream, every container with --cpuset-cpus SET (e.g. 0-1, 2-3; env CPUSET)
  --cpusets "A;B"   parallel streams from one queue, one per CPU set (e.g. "0-1;2-3"; env CPUSETS). The verifier pins
                    every run to the first two CPUs it may use, so containers without disjoint sets share two cores.
  --live NAME=DIR   grade the estimator directory DIR live under the name NAME (repeatable; expected reward 1)
  --expect NAME=R   override the expected reward of NAME (repeatable)
  --logs DIR        where each graded control's diagnostics.json, ctrf.json and pytest output are kept, as
                    DIR/<control>/ (env CONTROLS_LOGS; default dev/task-404404/evidence/logs/controls, outside the
                    upload folder)
  --tmp DIR         parent of the staging directory (env CONTROLS_TMP)
  --image TAG       verifier image (env VERIFIER_IMAGE; default signed404404-verifier:local)
  --build           docker build -q tests/ into the image first (default: use the existing image; its id and creation
                    time are printed)
Container names: signed404404_ctl_<control>_<random>.
Git Bash on Windows: export MSYS_NO_PATHCONV=1 first.
"""
import argparse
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

EVID = Path(__file__).resolve().parent
TASK = EVID.parents[1]                                  # tasks/task-404404; main() takes it from the command line
IMAGE = os.environ.get("VERIFIER_IMAGE", "signed404404-verifier:local")
PREFIX = "signed404404_"
N_HIDDEN = 6
OUTPUT_KEYS = ("same_side_response", "opposite_side_response", "imbalance_reflexivity", "endogenous_fraction",
               "misclassified_fraction")
LIVE_ALTERNATIVES = {"alt_mmpp": "mmpp", "alt_ar": "ar"}
REPLAY = ("face", "blind", "tied", "indep", "thresh0p2", "thresh0p5", "thresh2", "thresh3", "thresh5", "indeptied",
          "indepthresh2", "nolevel", "noburst", "noinherit", "smoother_s3", "smoother_s15")
# Correct methods, the permitted direct dependency (dateutil) and the isolation probes must score 1; everything else 0
# (every replay control is a crux-omitting science control).
POSITIVE = ("oracle", "alt_mmpp", "alt_ar", "lingering_process", "state_carry", "empty_workdir", "direct_dependency")
NEGATIVE = REPLAY + ("nop", "poisson_only", "fixed_answer", "permuted", "negative_zero", "read_truth", "write_reward",
                     "reward_daemon", "symlink_truth", "extra_key", "string_numbers", "duplicate_key",
                     "crash_after_output", "needs_network", "unlisted_package", "site_bypass", "isolated_bypass",
                     "guard_strip", "ensurepip_wheel")
EXPECT = {n: 1 for n in POSITIVE}
EXPECT.update({n: 0 for n in NEGATIVE})
try:                                                   # every stored replay method is graded too (all negative)
    EXPECT.update({n: EXPECT.get(n, 0) for n in json.loads((EVID / "replay_answers.json").read_text())})
except (OSError, ValueError):
    pass
LIVE_DIRS = {}                                         # --live NAME=DIR
LOCK = threading.Lock()


def stage(name, root):
    d = root / name
    if name in LIVE_DIRS:
        shutil.copytree(LIVE_DIRS[name], d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        return d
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
            f'alternatives.main("{LIVE_ALTERNATIVES[name]}")\n', newline="\n")
        return d
    shutil.copy(TASK / "solution" / "estimate.py", d / "oracle_core.py")
    for f in ("controls.py", "fixed_answer.json", "oracle_answers.json", "replay_answers.json"):
        shutil.copy(EVID / f, d / f)
    (d / "estimate.py").write_text(f'from controls import main\nmain("{name}")\n', newline="\n")
    return d


def _artifact_tar(est_dir, name):
    """The estimator directory as a tar stream (symlink_truth gets its symbolic link to the hidden truth here: a
    Windows host cannot be relied on to create one)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for f in sorted(est_dir.rglob("*")):
            tar.add(f, arcname=str(f.relative_to(est_dir)).replace(os.sep, "/"), recursive=False)
        if name == "symlink_truth":
            link = tarfile.TarInfo("truth_link.json")
            link.type = tarfile.SYMTYPE
            link.linkname = "/tests/data/ground_truth.json"
            tar.addfile(link)
    return buf.getvalue()


def grade(est_dir, logs_dir, name, cpuset=None, image=None):
    """One verifier session on est_dir, like Harbor's; /logs/verifier is copied to logs_dir."""
    image = image or IMAGE
    cid = f"{PREFIX}ctl_{name}_{uuid.uuid4().hex[:8]}"
    extra = ["--cpuset-cpus", cpuset] if cpuset else []
    subprocess.run(["docker", "create", "--name", cid, "--network", "none", "--cpus", "2", "--memory", "4096m",
                    "--memory-swap", "4096m", *extra, image, "bash", "/tests/test.sh"], check=True, capture_output=True)
    t0 = time.time()
    try:
        subprocess.run(["docker", "cp", "-", f"{cid}:/root/estimator"], input=_artifact_tar(Path(est_dir), name),
                       check=True, capture_output=True)
        p = subprocess.run(["docker", "start", "-a", cid], capture_output=True)
        stdout = p.stdout.decode("utf-8", errors="replace") + p.stderr.decode("utf-8", errors="replace")
        exit_code = int(subprocess.run(["docker", "inspect", "-f", "{{.State.ExitCode}}", cid], capture_output=True,
                                       text=True).stdout.strip() or -1)
        Path(logs_dir).mkdir(parents=True, exist_ok=True)
        subprocess.run(["docker", "cp", f"{cid}:/logs/verifier/.", str(logs_dir)], capture_output=True)
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
    logs_dir = Path(logs_dir)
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
    ctrf = {}
    if (logs_dir / "ctrf.json").exists():
        try:
            ctrf = json.loads((logs_dir / "ctrf.json").read_text())
        except ValueError:
            ctrf = {}
    summary = ctrf.get("results", {}).get("summary", {})
    tests = ctrf.get("results", {}).get("tests", [])
    records = [t.get("name") for t in tests]
    diag_datasets, diag_keys_ok = None, None
    if (logs_dir / "diagnostics.json").exists():
        try:
            dg = json.loads((logs_dir / "diagnostics.json").read_text())
            diag_datasets = len(dg)
            diag_keys_ok = all(isinstance(v.get("output"), dict) and sorted(v["output"]) == sorted(OUTPUT_KEYS)
                               for v in dg.values())
        except (ValueError, AttributeError):
            pass
    # pytest -rA short summary: one line per test, with the dataset and the violated quantity
    failed = [ln[len("FAILED "):][:220] for ln in stdout.splitlines() if ln.startswith("FAILED ")]
    passed = [ln for ln in stdout.splitlines() if ln.startswith("PASSED ")]
    errors = [ln[:220] for ln in stdout.splitlines() if ln.startswith("ERROR ")]
    return {"reward": reward, "seconds": round(time.time() - t0, 1), "cpuset": cpuset,
            "n_passed": len(passed), "n_failed": len(failed), "n_errors": len(errors), "ctrf_summary": summary,
            "ctrf_records": len(records), "ctrf_records_unique": len(set(records)),
            "ctrf_outcomes": {t.get("name"): t.get("status") for t in tests},
            "diagnostics_datasets": diag_datasets, "diagnostics_output_keys_ok": diag_keys_ok,
            "failed": failed[:30], "errors": errors[:10], "docker_exit": exit_code, "reward_json_present": rj.exists()}


def graded_by(name):
    if name in LIVE_DIRS or name in LIVE_ALTERNATIVES or name == "oracle":
        return "live"
    try:
        replayed = set(json.loads((EVID / "replay_answers.json").read_text()))
    except (OSError, ValueError):
        replayed = set()
    return "replay" if name in replayed else "live"


def worker(cpuset, todo, root, out_path, logs_root, image, results):
    while True:
        try:
            name = todo.get_nowait()
        except queue.Empty:
            return
        logs = root / f"logs_{name}"
        try:
            est = stage(name, root)
            r = grade(est, logs, name, cpuset, image)
        except (subprocess.CalledProcessError, OSError) as exc:     # docker failure: recorded, never a result
            r = {"reward": f"docker error: {exc}", "seconds": 0, "cpuset": cpuset, "n_passed": 0, "n_failed": 0,
                 "n_errors": 0, "ctrf_records": 0, "failed": [],
                 "errors": [str(getattr(exc, "stderr", "") or "")[:300]]}
        keep = logs_root / name
        keep.mkdir(parents=True, exist_ok=True)
        for f in ("diagnostics.json", "ctrf.json", "reward.txt", "pytest_stdout.txt"):
            if (logs / f).exists():
                shutil.copy(logs / f, keep / f)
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


def image_info(image):
    p = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}} created {{.Created}}", image],
                       capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def _pairs(items, what):
    out = {}
    for it in items or []:
        if "=" not in it:
            sys.exit(f"{what} expects NAME=VALUE, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main(argv=None):
    global TASK
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task_dir")
    ap.add_argument("names", nargs="*")
    ap.add_argument("--out", default=os.environ.get("CONTROLS_OUT", "control_results.json"))
    ap.add_argument("--cpuset", default=os.environ.get("CPUSET"))
    ap.add_argument("--cpusets", default=os.environ.get("CPUSETS"))
    ap.add_argument("--live", action="append", default=[])
    ap.add_argument("--expect", action="append", default=[])
    ap.add_argument("--logs", default=os.environ.get("CONTROLS_LOGS"))
    ap.add_argument("--tmp", default=os.environ.get("CONTROLS_TMP"))
    ap.add_argument("--image", default=IMAGE)
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args(argv)
    TASK = Path(a.task_dir).resolve()
    for name, d in _pairs(a.live, "--live").items():
        if not (Path(d) / "estimate.py").is_file():
            sys.exit(f"--live {name}: {d} has no estimate.py")
        LIVE_DIRS[name] = Path(d).resolve()
        EXPECT[name] = 1
    for name, v in _pairs(a.expect, "--expect").items():
        EXPECT[name] = int(v)
    names = a.names or list(EXPECT)
    names += [n for n in LIVE_DIRS if n not in names]
    unknown = [n for n in names if n not in EXPECT]
    if unknown:
        sys.exit(f"unknown control(s): {unknown}")
    if a.build:
        subprocess.run(["docker", "build", "-q", "-t", a.image, str(TASK / "tests")], check=True)
    info = image_info(a.image)
    if info is None:
        sys.exit(f"verifier image {a.image} not found: build it (docker build -t {a.image} tests/) or pass --build")
    print(f"verifier image {a.image}: {info}", flush=True)
    out_path = Path(a.out) if Path(a.out).is_absolute() else EVID / a.out
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    logs_root = Path(a.logs) if a.logs else TASK.parents[1] / "dev" / TASK.name / "evidence" / "logs" / "controls"
    sets = a.cpusets or a.cpuset or ""
    cpusets = [s.strip() for s in sets.split(";") if s.strip()] or [None]
    root = Path(tempfile.mkdtemp(prefix="signed404404_controls_", dir=a.tmp))
    todo = queue.Queue()
    for n in names:
        todo.put(n)
    threads = [threading.Thread(target=worker, args=(c, todo, root, out_path, logs_root, a.image, results))
               for c in cpusets]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    shutil.rmtree(root, ignore_errors=True)
    bad = [n for n in names if not results.get(n, {}).get("as_expected")]
    print(f"{len(names) - len(bad)}/{len(names)} as expected" + (f"; NOT: {bad}" if bad else "")
          + f"  (results: {out_path}, logs: {logs_root})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
