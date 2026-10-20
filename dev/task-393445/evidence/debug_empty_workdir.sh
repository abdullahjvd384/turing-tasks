#!/bin/bash
# Grade one control with the real verifier image and keep the full pytest output (debugging).
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/dev/task-393445/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/tasks/task-393445
cd "$EV"
D=$(mktemp -d ~/taclock-controls/dbg_XXXX); mkdir -p "$D/est" "$D/logs"; chmod 777 "$D/logs"
python3 - "$TASK" "$D/est" <<'PY'
import sys, shutil
from pathlib import Path
sys.argv = ["run_controls.py", sys.argv[1]]
import run_controls as R
d = R.stage("empty_workdir", Path(sys.argv[0]).parent) if False else None
PY
cp "$TASK/solution/estimate.py" "$D/est/oracle_core.py"; cp controls.py smoother_core.py fixed_answer.json oracle_answers.json "$D/est/"
sed 's/import estimate as O/import oracle_core as O/' "$TASK/solution/evidence/mmpp_comparator.py" > "$D/est/mmpp_core.py"
printf 'from controls import main\nmain("empty_workdir")\n' > "$D/est/estimate.py"
docker run --rm --network none --cpus 2 --memory 4096m -v "$D/est":/root/estimator:ro -v "$D/logs":/logs/verifier taclock-verifier:local bash /tests/test.sh > logs/debug_empty_workdir.log 2>&1
grep -E "FAILED|ERROR|passed|failed|not empty|Error" logs/debug_empty_workdir.log | head -20
