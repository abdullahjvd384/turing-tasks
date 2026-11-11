#!/bin/bash
# exit-path isolation check inside the verifier image (no container CPU limit, as its usage line says)
export MSYS_NO_PATHCONV=1
cd "$(dirname "$0")/../../.."
until grep -q "STREAM A DONE" dev/task-393448/docker/streamA.log; do sleep 20; done
cid=hasiso-$RANDOM
docker create --name $cid --network none --memory 4096m --memory-swap 4096m has-verifier:local python3 /tests/isolation_check.py > /dev/null
docker start -a $cid > tasks/task-393448/solution/evidence/isolation_check.txt 2>&1
echo "isolation exit $(docker inspect -f '{{.State.ExitCode}}' $cid)"
docker rm -f $cid > /dev/null
tail -2 tasks/task-393448/solution/evidence/isolation_check.txt
