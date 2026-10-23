#!/bin/bash
# Copy sanitised evidence into solution/evidence (code and .txt/.json only)
set -e
R=/c/Users/abdul/OneDrive/Desktop/Turing-tasks
E=$R/tasks/task-393545/solution/evidence
mkdir -p $E
cp $R/dev/task-393545/controls/make_controls.py $E/make_controls.py
cp $R/dev/task-393545/controls/expected.txt $E/control_expected.txt
cat $R/dev/task-393545/controls/wrappers/*.py > /dev/null
( for f in $R/dev/task-393545/controls/wrappers/*.py; do echo "===== $(basename $f)"; cat $f; done ) > $E/control_wrappers.txt
cp $R/dev/task-393545/evidence/logs/controls_summary.txt $E/control_results.txt; cp $R/dev/task-393545/evidence/logs/truth.log $E/truth_log.txt; cp $R/dev/task-393545/evidence/logs/time_alone.txt $E/time_alone.txt; cp $R/dev/task-393545/evidence/controls_table.md $E/controls_table.txt
python - <<PY
import json, glob, os
out = {}
for p in sorted(glob.glob("$R/dev/task-393545/evidence/logs/runs_*.json".replace("/c/", "C:/"))):
    out[os.path.basename(p)[5:-5]] = json.load(open(p))
json.dump(out, open("$E/control_runs.json".replace("/c/", "C:/"), "w"), indent=1)
PY
ls -la $E
