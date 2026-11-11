"""One-off: replace fit() .. end of the reference with the v2 block (dev helper, not shipped)."""
from pathlib import Path

root = Path(__file__).resolve().parents[2]
est = root / "tasks" / "task-393448" / "solution" / "estimate.py"
s = est.read_text(encoding="utf-8")
block = (Path(__file__).parent / "fit_v2_block.txt").read_text(encoding="utf-8")
s = s[:s.index("def fit(data_dir")] + block
est.write_text(s, encoding="utf-8", newline="\n")
print("ok", len(s.splitlines()))
