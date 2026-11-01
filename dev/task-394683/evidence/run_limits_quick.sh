#!/bin/bash
# WSL: test_run_limits alone in the verifier image under Harbor's caps (2 CPUs, 4096 MB), with a dummy estimator
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-394683
docker build -q -t split394683-verifier:local "$TASK/tests" || exit 1
mkdir -p $HOME/split394683-dummy; echo 'print(1)' > $HOME/split394683-dummy/estimate.py
docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m -v $HOME/split394683-dummy:/root/estimator:ro \
  split394683-verifier:local bash -c 'cd /tests && python3 -m pytest -q -p no:cacheprovider test_state.py -k "run_limits or graded_offline" 2>&1 | tail -5'
