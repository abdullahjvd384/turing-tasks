#!/bin/bash
# v2.0.0 Docker validation on this laptop (docker create / cp / start): five verifier runs on the offline oracle
# artifact (two streams) and every control (third stream), in parallel.
cd "$(dirname "$0")/../../.."
export MSYS_NO_PATHCONV=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
PY=.venv/Scripts/python.exe; T=tasks/task-390027; EV=$T/solution/evidence; W=dev/task-390027/evidence/logs/v2
$PY $EV/verifier_runs.py $T $W/oracle_artifact $W/determinism run1 run2 run3 --cpuset 0-1 --summary $EV/verifier_runs.txt > $W/streamA.log 2>&1 &
sleep 20
$PY $EV/verifier_runs.py $T $W/oracle_artifact $W/determinism run4 run5 --cpuset 2-3 --summary $EV/verifier_runs.txt > $W/streamB.log 2>&1 &
sleep 20
$PY $EV/run_controls.py $T --cpuset 4-5 --out control_results.json > $W/controls.log 2>&1 &
wait
echo "ALL DOCKER STREAMS DONE $(date)"
