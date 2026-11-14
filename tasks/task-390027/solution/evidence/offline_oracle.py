"""Offline oracle run of task 390027: the agent image (common390027-agent:local, built from environment/) runs
solution/solve.sh with no network, 2 CPUs and 4096 MB. solution/ goes in with docker cp (tar stream); /root/estimator
comes out afterwards as the oracle artifact (later graded by verifier_runs.py). No bind mounts.

usage: python offline_oracle.py <task_dir> <artifact_out_dir> OUT.txt [--cpuset 0-1] [--image TAG] [--build]
  --cpuset  docker --cpuset-cpus (env CPUSET)
  --image   agent image (env AGENT_IMAGE; default common390027-agent:local)
  --build   docker build -q environment/ into the image first (default: use the existing image)
Exit 0 only if solve.sh exits 0, the artifact is exactly estimate.py and its sha256 equals solution/estimate.py's.
Git Bash on Windows: export MSYS_NO_PATHCONV=1 first.
"""
import argparse
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("task_dir")
ap.add_argument("artifact_out_dir")
ap.add_argument("out_txt")
ap.add_argument("--cpuset", default=os.environ.get("CPUSET"))
ap.add_argument("--image", default=os.environ.get("AGENT_IMAGE", "common390027-agent:local"))
ap.add_argument("--build", action="store_true")
a = ap.parse_args()
TASK, ART, OUT = Path(a.task_dir).resolve(), Path(a.artifact_out_dir).resolve(), Path(a.out_txt)
IMAGE = a.image
CPUSET = ["--cpuset-cpus", a.cpuset] if a.cpuset else []


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if a.build:
    subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(TASK / "environment")], check=True)
info = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}} created {{.Created}}", IMAGE],
                      capture_output=True, text=True)
if info.returncode != 0:
    sys.exit(f"agent image {IMAGE} not found: build it (docker build -t {IMAGE} environment/) or pass --build")
if b"\r\n" in (TASK / "solution" / "solve.sh").read_bytes():
    sys.exit("solution/solve.sh has CRLF line endings (bash would fail): check out with LF")

cid = f"common390027_oracle_{uuid.uuid4().hex[:8]}"
subprocess.run(["docker", "create", "--name", cid, "--network", "none", "--cpus", "2", "--memory", "4096m",
                "--memory-swap", "4096m", *CPUSET, IMAGE, "bash", "/solution/solve.sh"], check=True, capture_output=True)
try:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        tar.add(TASK / "solution", arcname="solution",
                filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti)
    subprocess.run(["docker", "cp", "-", f"{cid}:/"], input=buf.getvalue(), check=True, capture_output=True)
    t0 = time.time()
    p = subprocess.run(["docker", "start", "-a", cid], capture_output=True)
    secs = time.time() - t0
    code = subprocess.run(["docker", "inspect", "-f", "{{.State.ExitCode}}", cid], capture_output=True,
                          text=True).stdout.strip()
    if ART.exists():
        shutil.rmtree(ART)
    ART.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["docker", "cp", f"{cid}:/root/estimator", str(ART)], check=True, capture_output=True)
finally:
    subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
files = sorted(str(f.relative_to(ART)).replace("\\", "/") for f in ART.rglob("*"))
art_sha = sha(ART / "estimate.py") if (ART / "estimate.py").is_file() else "missing"
ref_sha = sha(TASK / "solution" / "estimate.py")
L = [f"Offline oracle run: agent image {IMAGE} ({info.stdout.strip()}),",
     f"docker --network none --cpus 2 --memory 4096m{' --cpuset-cpus ' + a.cpuset if a.cpuset else ''}, "
     "command bash /solution/solve.sh",
     "(solution/ copied in with docker cp; /root/estimator copied out afterwards as the artifact)",
     f"exit {code}, {secs:.0f} s",
     f"artifact: {' '.join(files)}",
     f"{art_sha} *artifact/estimate.py",
     f"{ref_sha} *solution/estimate.py",
     f"artifact identical to solution/estimate.py: {'yes' if art_sha == ref_sha else 'NO'}",
     "--- solve.sh output"]
L += (p.stdout.decode("utf-8", "replace") + p.stderr.decode("utf-8", "replace")).strip().splitlines()
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
print("\n".join(L))
sys.exit(0 if code == "0" and files == ["estimate.py"] and art_sha == ref_sha else 1)
