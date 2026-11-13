"""Reward fault probes, the read-only probe, the in-image regeneration check and the exit-path isolation check of
#404404, with the real verifier image (signed404404-verifier:local). Files go in and logs come out with docker cp
(tar streams, no bind mounts), as in run_controls.py.

  collect    the test module fails at import (pytest exit 2)                        -> reward.txt must be 0
  bound      test.sh with the 4800-s session bound replaced by 20 s                  -> reward.txt must be 0
  sigterm    docker stop during the first estimator run (on hidden_1)               -> reward.txt must be 0
  sigkill    docker kill -s KILL during the first estimator run                     -> reward.txt must be 0
  readonly   probe_readonly.py: the deliverable is read-only for the runner during the runs
  regen      tests/generate_data.py inside the image reproduces /tests/data (6 hidden datasets + ground_truth.json)
             and the 3 development datasets byte for byte
  isolation  isolation_check.py (as root, no container CPU cap): every exit path and limit path

usage: python probes.py <task_dir> OUT.txt [faults] [readonly] [regen] [isolation]   (default: all)
         [--cpuset 0-1] [--iso-cpuset 0-3] [--image TAG] [--stop-wait 300]
  --cpuset      docker --cpuset-cpus of the fault / read-only / regeneration containers (env CPUSET)
  --iso-cpuset  of the isolation container; it needs at least three CPUs for cpu_widen / cpu_thread_widen
                (env ISO_CPUSET; default: no cpuset)
  --image       verifier image (env VERIFIER_IMAGE; default signed404404-verifier:local)
  --stop-wait   sigterm / sigkill: at most this many seconds of waiting for the estimator process to appear
                (docker top); the signal is sent 5 s after it appears
The deliverable of the fault probes is solution/estimate.py. Container names: signed404404_probe_<part>_<random>.
Exit 0 only if every selected part passes. Git Bash on Windows: export MSYS_NO_PATHCONV=1 first.
"""
import argparse
import io
import os
import stat
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path

EVID = Path(__file__).resolve().parent
PREFIX = "signed404404_"
SESSION = "timeout --kill-after=20 4800 pytest"
BOUNDED = "timeout --kill-after=5 20 pytest"
N_HIDDEN, N_DEV = 6, 3
LOG = []
A = None          # parsed options
TASK = None
RES = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def sh(*args, **kw):
    return subprocess.run(list(args), capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)


def put(cid, dest_dir, files):
    """files: {name in dest_dir: bytes}"""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        dirs = sorted({"/".join(n.split("/")[:k]) for n in files for k in range(1, n.count("/") + 1)})
        for dname in dirs:                                   # parent directories that do not exist in the image
            di = tarfile.TarInfo(dname)
            di.type = tarfile.DIRTYPE
            di.mode = 0o755
            tar.addfile(di)
        for name, data in files.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mode = 0o755
            tar.addfile(ti, io.BytesIO(data))
    subprocess.run(["docker", "cp", "-", f"{cid}:{dest_dir}"], input=buf.getvalue(), check=True, capture_output=True)


def put_tree(cid, src, arcname):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        tar.add(src, arcname=arcname)
    subprocess.run(["docker", "cp", "-", f"{cid}:/"], input=buf.getvalue(), check=True, capture_output=True)


def logs_of(cid):
    """/logs/verifier of a stopped container, read from a docker cp tar stream (owner and mode as in the container,
    which a Windows host directory would not show): {'.': 'mode owner', 'reward.txt': '<content>', other: size}."""
    p = subprocess.run(["docker", "cp", f"{cid}:/logs/verifier", "-"], capture_output=True)
    out = {}
    if p.returncode != 0:
        return {"error": p.stderr.decode("utf-8", "replace").strip()[:200]}
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as tar:
        for ti in tar.getmembers():
            name = ti.name.split("/", 1)[1] if "/" in ti.name else "."
            if ti.isdir() and name == ".":
                out["."] = f"mode {oct(stat.S_IMODE(ti.mode))} uid {ti.uid}"
            elif ti.isfile() and name.startswith("reward"):
                out[name] = tar.extractfile(ti).read().decode("utf-8", "replace").strip()
            elif ti.isfile():
                out[name] = f"{ti.size} bytes"
            else:
                out[name] = "link" if ti.issym() or ti.islnk() else "other"
    return out


def estimator_running(cid):
    top = sh("docker", "top", cid).stdout
    return any("/root/estimator/estimate.py" in ln for ln in top.splitlines())


def verifier(name, extra_files=None, stop=None):
    cid = f"{PREFIX}probe_{name}_{uuid.uuid4().hex[:6]}"
    sh("docker", "create", "--name", cid, *RES, A.image, "bash", "/tests/test.sh", check=True)
    note = ""
    try:
        put(cid, "/root/estimator", {"estimate.py": (TASK / "solution" / "estimate.py").read_bytes()})
        for dest, files in (extra_files or {}).items():
            put(cid, dest, files)
        if stop is None:
            sh("docker", "start", "-a", cid)
        else:
            sh("docker", "start", cid)
            t0, seen = time.time(), False
            while time.time() - t0 < A.stop_wait:
                if estimator_running(cid):
                    seen = True
                    break
                time.sleep(2)
            if seen:
                time.sleep(5)
            running = estimator_running(cid)
            note = (f"; estimator process seen after {time.time() - t0:.0f} s, running when signalled: "
                    f"{'yes' if running else 'NO'}" if seen else f"; estimator process NOT seen within {A.stop_wait} s")
            if stop == "TERM":
                sh("docker", "stop", "-t", "30", cid)
            else:
                sh("docker", "kill", "-s", "KILL", cid)
            sh("docker", "wait", cid)
        code = sh("docker", "inspect", "-f", "{{.State.ExitCode}}", cid).stdout.strip()
        tail = sh("docker", "logs", cid).stdout.strip().splitlines()[-2:]
        files = logs_of(cid)
    finally:
        sh("docker", "rm", "-f", cid)
    ok = files.get("reward.txt") == "0" and "reward.json" not in files
    say(f"{name}: container exit {code}{note}; /logs/verifier: {files}; {'PASS' if ok else 'FAIL'} "
        "(reward 0, no reward.json)")
    for ln in tail:
        say("    |", ln[:150])
    return ok


def faults():
    say("== reward fault probes (verifier image, the reference as deliverable)")
    test_sh = (TASK / "tests" / "test.sh").read_text()
    bounded = test_sh.replace(SESSION, BOUNDED)
    say("session-bound substitution lines:", bounded.count(BOUNDED))
    ok = verifier("collect", {"/tests": {"test_state.py": b'raise RuntimeError("probe: the test module fails at import")\n'}})
    ok &= verifier("bound", {"/tests": {"test.sh": bounded.encode()}})
    ok &= verifier("sigterm", stop="TERM")
    ok &= verifier("sigkill", stop="KILL")
    return ok


def readonly():
    say("== read-only deliverable (probe_readonly.py, as root in the verifier image)")
    cid = f"{PREFIX}probe_ro_{uuid.uuid4().hex[:6]}"
    sh("docker", "create", "--name", cid, *RES, A.image, "python3", "/probe_readonly.py", check=True)
    try:
        put(cid, "/", {"probe_readonly.py": (EVID / "probe_readonly.py").read_bytes()})
        r = sh("docker", "start", "-a", cid)
    finally:
        sh("docker", "rm", "-f", cid)
    for ln in (r.stdout + r.stderr).strip().splitlines():
        say("   ", ln)
    return "read-only probe: PASS" in r.stdout


def regen():
    say("== regeneration inside the verifier image")
    cid = f"{PREFIX}probe_regen_{uuid.uuid4().hex[:6]}"
    script = ("python3 /tests/generate_data.py /tmp/regen > /dev/null || exit 3; "
              "echo hidden datasets: $(ls -d /tmp/regen/tests/data/hidden_* | wc -l), "
              "development datasets: $(ls -d /tmp/regen/environment/data/dataset_* | wc -l); "
              "diff -r /tmp/regen/tests/data /tests/data && echo 'hidden files and ground_truth.json: identical'; "
              "diff -r /tmp/regen/environment/data /devdata && echo 'development files: identical'; "
              "sha256sum /tests/data/ground_truth.json; "
              "python3 -c 'import numpy, scipy; print(\"numpy\", numpy.__version__, \"scipy\", scipy.__version__)'")
    sh("docker", "create", "--name", cid, *RES, A.image, "bash", "-c", script, check=True)
    try:
        put_tree(cid, TASK / "environment" / "data", "devdata")
        r = sh("docker", "start", "-a", cid)
    finally:
        sh("docker", "rm", "-f", cid)
    out = r.stdout + r.stderr
    for ln in out.strip().splitlines():
        say("   ", ln)
    return (f"hidden datasets: {N_HIDDEN}, development datasets: {N_DEV}" in out
            and "hidden files and ground_truth.json: identical" in out and "development files: identical" in out)


def isolation():
    say("== exit-path isolation check (isolation_check.py as root, no container CPU cap; limits lowered inside)")
    cid = f"{PREFIX}probe_iso_{uuid.uuid4().hex[:6]}"
    iso = ["--cpuset-cpus", A.iso_cpuset] if A.iso_cpuset else []
    sh("docker", "create", "--name", cid, "--network", "none", *iso, A.image, "python3", "/check/isolation_check.py",
       check=True)
    try:
        put(cid, "/", {"check/isolation_check.py": (EVID / "isolation_check.py").read_bytes()})
        r = sh("docker", "start", "-a", cid)
        code = sh("docker", "inspect", "-f", "{{.State.ExitCode}}", cid).stdout.strip()
    finally:
        sh("docker", "rm", "-f", cid)
    for ln in (r.stdout + r.stderr).strip().splitlines():
        say("   ", ln[:200])
    say(f"isolation_check.py exit {code}")
    return code == "0"


def main():
    global A, TASK, RES
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir")
    ap.add_argument("out_txt")
    ap.add_argument("parts", nargs="*", help="faults readonly regen isolation (default: all)")
    ap.add_argument("--cpuset", default=os.environ.get("CPUSET"))
    ap.add_argument("--iso-cpuset", default=os.environ.get("ISO_CPUSET"))
    ap.add_argument("--image", default=os.environ.get("VERIFIER_IMAGE", "signed404404-verifier:local"))
    ap.add_argument("--stop-wait", type=int, default=300)
    A = ap.parse_args()
    TASK = Path(A.task_dir).resolve()
    RES = ["--network", "none", "--cpus", "2", "--memory", "4096m", "--memory-swap", "4096m",
           *(["--cpuset-cpus", A.cpuset] if A.cpuset else [])]
    parts = A.parts or ["faults", "readonly", "regen", "isolation"]
    bad = [p for p in parts if p not in ("faults", "readonly", "regen", "isolation")]
    if bad:
        sys.exit(f"unknown part(s): {bad}")
    if "faults" in parts and SESSION not in (TASK / "tests" / "test.sh").read_text():
        sys.exit(f"tests/test.sh has no '{SESSION}' line: update SESSION in probes.py")
    info = sh("docker", "image", "inspect", "-f", "{{.Id}} created {{.Created}}", A.image)
    if info.returncode != 0:
        sys.exit(f"verifier image {A.image} not found")
    say(f"verifier image {A.image}: {info.stdout.strip()}")
    verdict = {}
    for part in parts:
        verdict[part] = {"faults": faults, "readonly": readonly, "regen": regen, "isolation": isolation}[part]()
    say("== verdict: " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in verdict.items()))
    Path(A.out_txt).parent.mkdir(parents=True, exist_ok=True)
    Path(A.out_txt).write_text("\n".join(LOG) + "\n", encoding="utf-8", newline="\n")
    sys.exit(0 if all(verdict.values()) else 1)


if __name__ == "__main__":
    main()
