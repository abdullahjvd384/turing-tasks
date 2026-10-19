"""Regenerate every #382838 dataset from the shipped generator into a fresh directory and compare byte for byte with
the task's files. usage: python dev/task-382838/provenance/regen_check_v6.py (from the repository root)"""
import filecmp
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "task-382838"
work = Path(tempfile.mkdtemp(prefix="regen_check_", dir=ROOT / "dev" / "task-382838" / ".tmp"))
subprocess.run([sys.executable, str(TASK / "tests" / "generate_data.py"), str(work)], check=True, stdout=subprocess.DEVNULL)
ok = True
for k in range(1, 7):
    for f in ("reports.csv", "store.json"):
        same = filecmp.cmp(work / "hidden" / f"hidden_{k}" / f"hidden_{f}", TASK / "tests" / "data" / f"hidden_{k}" / f"hidden_{f}", shallow=False)
        ok &= same
for k in range(1, 4):
    for f in ("reports.csv", "store.json"):
        ok &= filecmp.cmp(work / "dev" / f"store_{k}" / f, TASK / "environment" / "data" / f"store_{k}" / f, shallow=False)
ok &= filecmp.cmp(work / "hidden" / "ground_truth.json", TASK / "tests" / "data" / "ground_truth.json", shallow=False)
print("identical:", ok, " sha256 ground_truth:", hashlib.sha256((TASK / "tests/data/ground_truth.json").read_bytes()).hexdigest())
