#!/bin/bash
# After chain_v5.sh: assemble evidence, regenerate the tables, fill the README numbers, check and build the zip.
set -e
cd "C:/Users/abdul/OneDrive/Desktop/Turing-tasks"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
python dev/task-394683/evidence/build_answers.py
python - <<'PY'
p = "tasks/task-394683/README.md"
s = open(p, encoding="utf-8").read()
a = s.index("| Control | What it does |"); b = s.index("\n\nNot run", a)
s = s[:a] + "CONTROLS_TABLE" + s[b:]
open(p, "w", encoding="utf-8", newline="\n").write(s)
PY
python dev/task-394683/evidence/make_tables.py > dev/task-394683/evidence/logs/make_tables_v5.log
grep -A1 "^Tolerance rule" dev/task-394683/evidence/logs/make_tables_v5.log
python - <<'PY'
import re
t = open("tasks/task-394683/solution/evidence/calibration_table.txt", encoding="utf-8").read()
w = float(re.search(r"reference v5 ([0-9.]+)", t).group(1))
m = re.search(r"margin is ([0-9.]+)x", t).group(1)
p = "tasks/task-394683/README.md"
s = open(p, encoding="utf-8").read().replace("V5WORST", f"{w:.4f}").replace("V5MARGIN", m)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("README filled: worst", w, "margin", m)
PY
python tools/make_upload.py --check 394683 2>&1 | tail -n 15
python tools/make_upload.py 394683 2>&1 | tail -n 5
echo FINISH_DONE
