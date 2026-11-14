"""Reward fault probes, the read-only probe, the in-image regeneration check and the exit-path isolation check of
#381730, with the real verifier image (381730-verifier:local). Files go in and logs come out with docker cp (no
bind mounts), as in run_controls.py.

  collect    the test module fails at import (pytest exit 2)              -> reward.txt must be 0
  bound      test.sh with the 4800-s session bound replaced by 20 s        -> reward.txt must be 0
  sigterm    docker stop 90 s into the verifier session                   -> reward.txt must be 0
  sigkill    docker kill -s KILL 90 s into the session                    -> reward.txt must be 0
  readonly   probe_readonly.py: the deliverable is read-only for the runner during the runs
  regen      tests/generate_data.py inside the image reproduces /tests/data (hidden files, ground_truth.json), the
             development data and dev/task-381730/provenance/dev_truth.json byte for byte
  isolation  isolation_check.py (as root, no container CPU cap): every exit path and limit path

usage: python probes.py <task_dir> OUT.txt [faults] [readonly] [regen] [isolation]   (default: all)
  env VERIFIER_IMAGE, CPUSET (--cpuset-cpus of the fault / read-only / regeneration containers), ISO_CPUSET (of the
  isolation container; it needs at least three CPUs for cpu_widen; default: no cpuset)
"""
import io
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

TASK = Path(sys.argv[1]).resolve()
EVID = Path(__file__).resolve().parent
IMAGE = os.environ.get("VERIFIER_IMAGE", "381730-verifier:local")
CPUSET = ["--cpuset-cpus", os.environ["CPUSET"]] if os.environ.get("CPUSET") else []
ISO_CPUSET = ["--cpuset-cpus", os.environ["ISO_CPUSET"]] if os.environ.get("ISO_CPUSET") else []
RES = ["--network", "none", "--cpus", "2", "--memory", "4096m", "--memory-swap", "4096m", *CPUSET]
SESSION = "timeout --kill-after=20 4800 pytest"
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.append(s)


def sh(*args, **kw):
    return subprocess.run(list(args), capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)


def put(cid, dest_dir, files):
    """files: {name in dest_dir: bytes}"""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        dirs = sorted({"/".join(n.split("/")[:k]) for n in files for k in range(1, n.count("/") + 1)})
        for dname in dirs:                                   # parent directories that do not exist in the image
            di = tarfile.TarInfo(dname); di.type = tarfile.DIRTYPE; di.mode = 0o755
            tar.addfile(di)
        for name, data in files.items():
            ti = tarfile.TarInfo(name); ti.size = len(data); ti.mode = 0o755
            tar.addfile(ti, io.BytesIO(data))
    subprocess.run(["docker", "cp", "-", f"{cid}:{dest_dir}"], input=buf.getvalue(), check=True, capture_output=True)


def logs_of(cid):
    d = Path(tempfile.mkdtemp(prefix="t381730_probe_"))
    sh("docker", "cp", f"{cid}:/logs/verifier/.", str(d))
    return {p.name: (p.read_text(errors="replace").strip() if p.name.startswith("reward") else f"{p.stat().st_size} bytes")
            for p in sorted(d.iterdir())}


def verifier(name, extra_files=None, stop=None):
    cid = f"t381730probe-{name}-{uuid.uuid4().hex[:6]}"
    sh("docker", "create", "--name", cid, *RES, IMAGE, "bash", "/tests/test.sh", check=True)
    try:
        put(cid, "/root/estimator", {"estimate.py": (TASK / "solution" / "estimate.py").read_bytes()})
        for dest, files in (extra_files or {}).items():
            put(cid, dest, files)
        if stop is None:
            sh("docker", "start", "-a", cid)
        else:
            sh("docker", "start", cid); time.sleep(90)
            if stop == "TERM":
                sh("docker", "stop", "-t", "30", cid)
            else:
                sh("docker", "kill", "-s", "KILL", cid)
        code = sh("docker", "inspect", "-f", "{{.State.ExitCode}}", cid).stdout.strip()
        tail = sh("docker", "logs", cid).stdout.strip().splitlines()[-2:]
        files = logs_of(cid)
    finally:
        sh("docker", "rm", "-f", cid)
    ok = files.get("reward.txt") == "0" and "reward.json" not in files
    say(f"{name}: container exit {code}; /logs/verifier: {files}; {'PASS' if ok else 'FAIL'} (reward 0, no reward.json)")
    for ln in tail:
        say("    |", ln[:150])
    return ok


def faults():
    say("== reward fault probes (verifier image, the reference as deliverable)")
    test_sh = (TASK / "tests" / "test.sh").read_text()
    bounded = test_sh.replace(SESSION, "timeout --kill-after=5 20 pytest")
    say("session-bound substitution lines:", bounded.count("timeout --kill-after=5 20 pytest"))
    verifier("collect", {"/tests": {"test_state.py": b'raise RuntimeError("probe: the test module fails at import")\n'}})
    verifier("bound", {"/tests": {"test.sh": bounded.encode()}})
    verifier("sigterm", stop="TERM")
    verifier("sigkill", stop="KILL")


def readonly():
    say("== read-only deliverable (probe_readonly.py, as root in the verifier image)")
    cid = f"t381730probe-ro-{uuid.uuid4().hex[:6]}"
    sh("docker", "create", "--name", cid, *RES, IMAGE, "python3", "/probe_readonly.py", check=True)
    put(cid, "/", {"probe_readonly.py": (EVID / "probe_readonly.py").read_bytes()})
    r = sh("docker", "start", "-a", cid); sh("docker", "rm", "-f", cid)
    for ln in (r.stdout + r.stderr).strip().splitlines():
        say("   ", ln)


def regen():
    say("== regeneration inside the verifier image")
    cid = f"t381730probe-regen-{uuid.uuid4().hex[:6]}"
    script = ("python3 /tests/generate_data.py /tmp/regen --dev-truth /tmp/regen_dev_truth.json > /dev/null || exit 3; "
              "echo hidden files: $(find /tmp/regen/tests/data -name 'hidden_*.csv' | wc -l), "
              "development files: $(find /tmp/regen/environment/data -name '*.csv' | wc -l); "
              "diff -rq /tmp/regen/tests/data /tests/data && echo 'hidden files and ground_truth.json: identical'; "
              "diff -rq /tmp/regen/environment/data /devdata && echo 'development files: identical'; "
              "if [ -f /devtruth/dev_truth.json ]; then cmp /tmp/regen_dev_truth.json /devtruth/dev_truth.json "
              "&& echo 'development truth (dev/task-381730/provenance/dev_truth.json, not shipped): identical'; fi; "
              "sha256sum /tests/data/ground_truth.json; "
              "python3 -c 'import numpy, scipy; print(\"numpy\", numpy.__version__, \"scipy\", scipy.__version__)'")
    sh("docker", "create", "--name", cid, "--network", "none", *CPUSET, IMAGE, "bash", "-c", script, check=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        tar.add(TASK / "environment" / "data", arcname="devdata")
        dev_truth = TASK.parents[1] / "dev" / "task-381730" / "provenance" / "dev_truth.json"
        if dev_truth.exists():
            tar.add(dev_truth, arcname="devtruth/dev_truth.json")
    subprocess.run(["docker", "cp", "-", f"{cid}:/"], input=buf.getvalue(), check=True, capture_output=True)
    r = sh("docker", "start", "-a", cid); sh("docker", "rm", "-f", cid)
    for ln in (r.stdout + r.stderr).strip().splitlines():
        say("   ", ln)


def isolation():
    say("== exit-path isolation check (isolation_check.py as root, no container CPU cap; limits lowered inside)")
    cid = f"t381730probe-iso-{uuid.uuid4().hex[:6]}"
    sh("docker", "create", "--name", cid, "--network", "none", *ISO_CPUSET, IMAGE, "python3", "/check/isolation_check.py",
       check=True)
    put(cid, "/", {"check/isolation_check.py": (EVID / "isolation_check.py").read_bytes()})
    r = sh("docker", "start", "-a", cid)
    code = sh("docker", "inspect", "-f", "{{.State.ExitCode}}", cid).stdout.strip()
    sh("docker", "rm", "-f", cid)
    for ln in (r.stdout + r.stderr).strip().splitlines():
        say("   ", ln[:200])
    say(f"isolation_check.py exit {code}")


def main(out, parts):
    test_sh = (TASK / "tests" / "test.sh").read_text()
    if "faults" in parts and SESSION not in test_sh:
        sys.exit(f"tests/test.sh has no '{SESSION}' line: update SESSION in probes.py")
    for part in parts:
        {"faults": faults, "readonly": readonly, "regen": regen, "isolation": isolation}[part]()
    Path(out).write_text("\n".join(LOG) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[2], sys.argv[3:] or ["faults", "readonly", "regen", "isolation"])
