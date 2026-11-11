"""One-off (2026-11-11): Evaluation framing FAIL on #393448 -> variant 14 (the judge's own rewrite)."""
from pathlib import Path

root = Path(__file__).resolve().parents[2]
ins = root / "tasks" / "task-393448" / "instruction.md"
s = ins.read_text(encoding="utf-8")
old = ("The task is solved only if the deliverable meets every listed bound on each of the six additional datasets; "
       "meeting only some bounds does not satisfy the task.")
new = ("The deliverable must meet every listed bound on each of the six additional datasets, not just a subset of those "
       "bounds.")
assert s.count(old) == 1
ins.write_text(s.replace(old, new), encoding="utf-8", newline="\n")

toml = root / "tasks" / "task-393448" / "task.toml"
t = toml.read_text(encoding="utf-8")
assert 'version = "1.0.0"' in t
toml.write_text(t.replace('version = "1.0.0"', 'version = "1.0.1"'), encoding="utf-8", newline="\n")

mu = root / "tools" / "make_upload.py"
m = mu.read_text(encoding="utf-8")
anchor = "    v9 = v9 or v11 or v12 or v13\n"
assert anchor in m
add = (
    "    # Variant 13 then FAILED Evaluation framing on #393448 (Task Data Validation AR 2026-11-11, 4.7; Output contract,\n"
    "    # Writing quality and every other dimension PASS): \"frames the all-bounds requirement as a condition for solving\n"
    "    # the task\", after passing framing on #404404 and #404510. The judge's rewrite, used verbatim as variant 14:\n"
    "    #   \"The deliverable must meet every listed bound on each of the six additional datasets, not just a subset of\n"
    "    #    those bounds.\"\n"
    "    # (v12's requirement form; v12 passed every dimension on #393545 and later ARs, failed check 10 once on #393474).\n"
    "    # The judges are not deterministic: when one flags the sentence, use that judge's own rewrite.\n"
    "    v14 = re.search(r\"\\bThe deliverable must meet every listed bound on each of the \\w+ additional \"\n"
    "                    r\"(datasets?|line lists?), not just a subset of those bounds\\.\", flat, re.I)\n"
    "    v9 = v9 or v11 or v12 or v13 or v14\n")
m = m.replace(anchor, add)
mu.write_text(m, encoding="utf-8", newline="\n")
print("instruction, task.toml and make_upload.py updated")
