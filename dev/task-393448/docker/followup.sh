#!/bin/bash
export MSYS_NO_PATHCONV=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 SKIP_BUILD=1 CPUSET=4-5
cd "$(dirname "$0")/../../.."
T=tasks/task-393448; E=$T/solution/evidence; D=dev/task-393448; PY=.venv/Scripts/python.exe
until grep -q "STREAM A DONE" $D/docker/streamA.log; do sleep 15; done
$PY $E/verifier_runs.py $T $D/docker/oracle_artifact $E/determinism run_3 run_4 run_5
cid=hasiso-$RANDOM
docker create --name $cid --network none --memory 4096m --memory-swap 4096m has-verifier:local python3 /tests/isolation_check.py > /dev/null
docker start -a $cid > $E/isolation_check.txt 2>&1
echo "isolation exit $(docker inspect -f '{{.State.ExitCode}}' $cid)"; docker rm -f $cid > /dev/null
tail -1 $E/isolation_check.txt
echo FOLLOWUP DONE
