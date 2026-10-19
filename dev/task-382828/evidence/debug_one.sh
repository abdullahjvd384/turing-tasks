#!/bin/bash
# usage: bash debug_one.sh <control>   (WSL) - grade one control and print the verifier's full output
set -uo pipefail
REPO=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks
cd "$REPO/dev/task-382828/evidence"
name=$1
root=$(mktemp -d)
mkdir -p "$root/logs" && chmod 777 "$root/logs"
est=$(python3 -c "
import sys; sys.argv=['x','$REPO/tasks/task-382828']
from pathlib import Path
import run_controls as R
print(R.stage('$name', Path('$root/stage')))
" | tail -1)
docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m -v "$est:/root/estimator:ro" \
  -v "$root/logs:/logs/verifier" plantlat-verifier:local bash /tests/test.sh > "$root/out.txt" 2>&1
echo "docker exit=$?"
grep -E "PASSED|FAILED|ERROR|Error|error|reward|exit" "$root/out.txt" | head -40
tail -25 "$root/out.txt"
ls -la "$root/logs"; cat "$root/logs/reward.txt" 2>/dev/null
