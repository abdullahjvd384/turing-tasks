#!/bin/bash
# Grade saved blind-trial agent programs with the current (v1.1.0) verifier image. usage: bash grade_agents.sh name...
set -uo pipefail
E=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-382876/evidence
docker info >/dev/null 2>&1; docker info >/dev/null 2>&1
docker build -q -t incubation-verifier:local /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-382876/tests >/dev/null
for t in "$@"; do
  w=$(mktemp -d); mkdir -p $w/est $w/logs; chmod 777 $w/logs
  cp $E/blind_trials/$t/*.py $w/est/
  s=$(date +%s)
  docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m -v $w/est:/root/estimator:ro -v $w/logs:/logs/verifier \
      incubation-verifier:local bash /tests/test.sh > $w/out.txt 2>&1
  echo "== $t reward=$(cat $w/logs/reward.txt 2>/dev/null) $(( $(date +%s) - s ))s"
  grep -E "^FAILED" $w/out.txt | cut -c1-160
done
