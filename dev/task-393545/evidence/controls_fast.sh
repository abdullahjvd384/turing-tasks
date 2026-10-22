#!/bin/bash
# Fast controls from stream c's queue, run now in parallel (stream c keeps its long frailty_naive row).
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545
cd "$EV"
export CONTROLS_TMP=$HOME/bout-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_e.json python3 run_controls.py "$TASK" nop fixed_answer crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key string_numbers > logs/controls_e.log 2>&1
echo "fast done"
