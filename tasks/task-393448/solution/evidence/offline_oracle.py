"""Offline oracle run in the agent image: docker --network none --cpus 2 --memory 4096m, bash /solution/solve.sh.
solution/ goes in with docker cp, /root/estimator comes out as the artifact (no bind mounts).

usage: python3 offline_oracle.py <task_dir> <artifact_out_dir> OUT.txt
"""
import hashlib
import subprocess
import sys
import time
import uuid
from pathlib import Path

TASK, ART, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3])
IMAGE = "has-env:local"
cid = f"hasoracle-{uuid.uuid4().hex[:6]}"
subprocess.run(["docker", "create", "--name", cid, "--network", "none", "--cpus", "2", "--memory", "4096m",
                "--memory-swap", "4096m", IMAGE, "bash", "/solution/solve.sh"], check=True, capture_output=True)
try:
    subprocess.run(["docker", "cp", str(TASK / "solution"), f"{cid}:/solution"], check=True, capture_output=True)
    t0 = time.time()
    p = subprocess.run(["docker", "start", "-a", cid], capture_output=True, text=True)
    secs = round(time.time() - t0, 1)
    code = subprocess.run(["docker", "inspect", "-f", "{{.State.ExitCode}}", cid], capture_output=True,
                          text=True).stdout.strip()
    ART.mkdir(parents=True, exist_ok=True)
    subprocess.run(["docker", "cp", f"{cid}:/root/estimator/.", str(ART)], check=True, capture_output=True)
finally:
    subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
lines = [f"Offline oracle run: agent image {IMAGE}, docker --network none --cpus 2 --memory 4096m, command bash "
         "/solution/solve.sh", "(solution/ copied in with docker cp; /root/estimator copied out afterwards as the artifact)",
         f"exit {code}, {secs} s", "artifact: " + " ".join(sorted(q.name for q in ART.iterdir())),
         f"{h(ART / 'estimate.py')} *artifact/estimate.py", f"{h(TASK / 'solution' / 'estimate.py')} *solution/estimate.py",
         "--- solve.sh output"] + p.stdout.strip().splitlines()[-3:]
OUT.write_text("\n".join(lines) + "\n", newline="\n")
print("\n".join(lines))
