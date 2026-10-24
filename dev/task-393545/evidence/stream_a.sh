#!/bin/bash
# One verifier stream (each container: 2 CPUs, 4096 MB, no network).
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545
mkdir -p ~/panel-controls-a
cd "$EV"
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 5; done
export PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_TMP=$HOME/panel-controls-a CONTROLS_OUT=control_results_a.json python3 run_controls.py "$TASK" oracle comparator no_misclass w_two_state lingering_process > logs/controls_a.log 2>&1
echo STREAM_A_DONE
