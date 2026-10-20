"""Generate every #382838 dataset into a fresh directory and install it into the task folder (v6 data).
usage: python dev/task-382838/provenance/install_v6.py   (from the repository root)"""
import filecmp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "task-382838"
PROV = Path(__file__).resolve().parent
work = Path(tempfile.mkdtemp(prefix="regen_v6b_", dir=ROOT / "dev" / "task-382838" / ".tmp"))
old_truth = (TASK / "tests" / "data" / "ground_truth.json").read_bytes()
subprocess.run([sys.executable, str(PROV / "generate_data.py"), str(work)], check=True, stdout=subprocess.DEVNULL)
for d in sorted((work / "dev").iterdir()):
    shutil.copytree(d, TASK / "environment" / "data" / d.name, dirs_exist_ok=True)
for d in sorted((work / "hidden").iterdir()):
    if d.is_dir():
        shutil.copytree(d, TASK / "tests" / "data" / d.name, dirs_exist_ok=True)
shutil.copy(work / "hidden" / "ground_truth.json", TASK / "tests" / "data" / "ground_truth.json")
shutil.copy(work / "dev_truth.json", PROV / "dev_truth.json")
shutil.copy(PROV / "generate_data.py", TASK / "tests" / "generate_data.py")
print("truth unchanged" if (work / "hidden" / "ground_truth.json").read_bytes() == old_truth else "TRUTH CHANGED")
print("installed from", work.name)
