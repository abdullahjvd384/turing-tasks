#!/bin/bash
# Offline oracle check: the agent image builds, holds no answer-bearing file, and solve.sh runs without network.
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
TASK="$REPO/tasks/task-381775"
docker build -q -t prefsamp-agent:local "$TASK/environment"
docker run --rm --network none prefsamp-agent:local bash -c '
echo "/root:"; ls -A /root; echo "/root/estimator:"; ls -A /root/estimator; echo "/root/data:"; ls /root/data /root/data/site_1
echo "answer-bearing files found:"; find / -xdev \( -name "ground_truth.json" -o -name "hidden_*" -o -name "solve.sh" -o -name "truth_all.json" -o -name "generate_data.py" \) -not -path "/proc/*" 2>/dev/null | wc -l
python3 -c "import numpy, scipy, pandas, numba; print(numpy.__version__, scipy.__version__, pandas.__version__, numba.__version__)"'
echo "== solve.sh with --network none, 2 CPUs, 4 GB"
start=$(date +%s)
docker run --rm --network none --cpus 2 --memory 4g -v "$TASK/solution:/solution:ro" prefsamp-agent:local bash /solution/solve.sh
echo "exit $? after $(( $(date +%s) - start )) s"
