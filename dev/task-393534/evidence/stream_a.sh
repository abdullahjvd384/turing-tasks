#!/bin/bash
# Stream A (verifier container: 2 CPUs, 4096 MB, no network): the reference live, then the replayed science controls.
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393534/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393534
mkdir -p ~/queue-controls-a
cd "$EV"
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 5; done
export PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_TMP=$HOME/queue-controls-a CONTROLS_OUT=control_results_a.json python3 run_controls.py "$TASK" oracle comparator constant_rate two_state displayed_queue smoother_5 smoother_15 > logs/controls_a.log 2>&1
echo STREAM_A_DONE
