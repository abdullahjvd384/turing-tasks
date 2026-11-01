"""README v1.1.0: replace the controls table with the v1.1 grades (oracle row from the five verifier runs)."""
from pathlib import Path

p = Path("tasks/task-393545/README.md")
s = p.read_text(encoding="utf-8")
new = Path("dev/task-393545/evidence/ctab.txt").read_text(encoding="utf-8").strip()
new = new.replace("| 1 | ORACLE_REWARD | ORACLE_FAILED |", "| 1 | 1 | 0 of 28 |")
a = s.index("| Control | What it does | Expected | Reward | Failed checks |")
b = s.index("| `empty_workdir` |", a)
b = s.index("\n", b) + 1
s = s[:a] + new + "\n" + s[b:]
p.write_text(s, encoding="utf-8", newline="\n")
print("controls table replaced;", s.count("| Control | What it does"), "table(s)")
