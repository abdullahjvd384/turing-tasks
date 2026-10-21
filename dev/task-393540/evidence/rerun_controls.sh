#!/bin/bash
# Re-grade the controls whose first runs hit the 600-s limit because another session's verifier ran at the
# same time (2026-10-21): oracle and mmpp in parallel (2 x 2 CPUs on a 4-thread machine), then session_level.
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393540/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393540
cd "$EV"
export CONTROLS_TMP=$HOME/bperr-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_e.json python3 run_controls.py "$TASK" oracle > logs/controls_e.log 2>&1 &
CONTROLS_OUT=control_results_f.json python3 run_controls.py "$TASK" mmpp > logs/controls_f.log 2>&1 &
wait
CONTROLS_OUT=control_results_g.json python3 run_controls.py "$TASK" session_level > logs/controls_g.log 2>&1
echo "reruns done"
