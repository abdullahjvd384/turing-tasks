export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
cd /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-381774/infra/stage/task/solution/evidence
python3 - <<'PY'
import os, sys, tempfile, subprocess
from pathlib import Path
sys.argv = ["x", "/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-381774/infra/stage/task"]
os.environ["VERIFIER_IMAGE"] = "unrec381774-verifier:tmp"
import run_controls as R
root = Path(tempfile.mkdtemp(prefix="dbg_", dir=os.path.expanduser("~/unrec381774-controls")))
est = R.stage("nop", root); logs = root / "logs"; logs.mkdir(); logs.chmod(0o777)
print("IMAGE", R.IMAGE, "est", est)
p = subprocess.run(["docker", "run", "--rm", "--network", "none", "--cpus", "2", "--memory", "4096m", "--memory-swap", "4096m", "-v", f"{est}:/root/estimator:ro", "-v", f"{logs}:/logs/verifier", R.IMAGE, "true"], capture_output=True, text=True)
print(p.returncode, p.stderr[-800:])
PY
