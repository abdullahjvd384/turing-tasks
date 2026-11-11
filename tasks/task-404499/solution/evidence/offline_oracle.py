"""Offline oracle run of task 404499: the agent image (patient404499-agent:local, built from environment/) runs
solution/solve.sh with no network, 2 CPUs and 4096 MB. solution/ goes in with docker cp; /root/estimator comes out
afterwards as the oracle artifact (later graded by verifier_runs.py). No bind mounts.

usage: python offline_oracle.py <task_dir> <artifact_out_dir> OUT.txt
  env AGENT_IMAGE (default patient404499-agent:local), CPUSET (docker --cpuset-cpus)
"""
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

TASK, ART, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3])
IMAGE = os.environ.get("AGENT_IMAGE", "patient404499-agent:local")
CPUSET = ["--cpuset-cpus", os.environ["CPUSET"]] if os.environ.get("CPUSET") else []


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


cid = f"patientoracle-{uuid.uuid4().hex[:8]}"
subprocess.run(["docker", "create", "--name", cid, "--network", "none", "--cpus", "2", "--memory", "4096m",
                "--memory-swap", "4096m", *CPUSET, IMAGE, "bash", "/solution/solve.sh"], check=True, capture_output=True)
try:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        tar.add(TASK / "solution", arcname="solution")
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
L = [f"Offline oracle run: agent image {IMAGE}, docker --network none --cpus 2 --memory 4096m, command bash /solution/solve.sh",
     "(solution/ copied in with docker cp; /root/estimator copied out afterwards as the artifact)",
     f"exit {code}, {secs:.0f} s",
     f"artifact: {' '.join(files)}",
     f"{sha(ART / 'estimate.py')} *artifact/estimate.py",
     f"{sha(TASK / 'solution' / 'estimate.py')} *solution/estimate.py",
     "--- solve.sh output"]
L += (p.stdout.decode("utf-8", "replace") + p.stderr.decode("utf-8", "replace")).strip().splitlines()
OUT.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
print("\n".join(L))
sys.exit(0 if code == "0" and files == ["estimate.py"] and sha(ART / "estimate.py") == sha(TASK / "solution" / "estimate.py")
         else 1)
