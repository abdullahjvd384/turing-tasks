"""Inside the verifier image: regenerate every dataset and the hidden truth with tests/generate_data.py into a
scratch directory and compare SHA-256 digests with the shipped files (hidden files under /tests/data, development
files mounted at /task/environment/data). Prints one line per file and exits non-zero on any mismatch.

usage: docker run --rm -v <task dir>:/task:ro mixing-verifier:local python3 /task/solution/evidence/image_check.py"""
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

tmp = Path(tempfile.mkdtemp())
(tmp / "tests").mkdir()
subprocess.run([sys.executable, "/tests/generate_data.py", str(tmp)], check=True, stdout=subprocess.DEVNULL)
pairs = [(tmp / "tests" / "data" / "ground_truth.json", Path("/tests/data/ground_truth.json"))]
for k in range(1, 7):
    pairs.append((tmp / "tests" / "data" / f"hidden_{k}" / "hidden_snapshots.npy",
                  Path(f"/tests/data/hidden_{k}/hidden_snapshots.npy")))
for k in range(1, 4):
    pairs.append((tmp / "environment" / "data" / f"dataset_{k}" / "snapshots.npy",
                  Path(f"/task/environment/data/dataset_{k}/snapshots.npy")))
ok = True
for new, shipped in pairs:
    a = hashlib.sha256(new.read_bytes()).hexdigest()
    b = hashlib.sha256(shipped.read_bytes()).hexdigest()
    ok &= a == b
    print(f"{'OK  ' if a == b else 'DIFF'} {shipped}  sha256 {b[:16]}")
print("ALL FILES REPRODUCED BYTE FOR BYTE" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
