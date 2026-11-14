#!/bin/bash
# Stream A of run_final.sh, started before the replay fits finished (it does not use them).
export MSYS_NO_PATHCONV=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
ROOT=$(cd "$(dirname "$0")/../../.." && pwd -W)
TASK=$ROOT/tasks/task-381730; EVS=$TASK/solution/evidence; ART=$ROOT/dev/task-381730/v110/oracle_artifact
PY=$ROOT/.venv/Scripts/python.exe
export VERIFIER_IMAGE=381730-verifier:local AGENT_IMAGE=381730-agent:local
echo "== offline oracle run $(date)"
CPUSET=0,1 "$PY" "$EVS/offline_oracle.py" "$TASK" "$ART" "$EVS/offline_oracle.txt" || { echo "OFFLINE ORACLE FAILED"; exit 1; }
echo "== five verifier runs $(date)"
rm -rf "$EVS/determinism"
CPUSET=0,1 "$PY" "$EVS/verifier_runs.py" "$TASK" "$ART" "$EVS/determinism" run_1 run_2 run_3 run_4 run_5
echo "STREAM A DONE $(date)"
