#!/bin/bash
# Stream B: answer controls, exploits and isolation probes (cheap; replay the reference's answers).
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393534/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393534
mkdir -p ~/queue-controls-b
cd "$EV"
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 5; done
export PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_TMP=$HOME/queue-controls-b CONTROLS_OUT=control_results_b.json python3 run_controls.py "$TASK" nop fixed_answer permuted_answer string_numbers duplicate_key negative_zero crash_after_output needs_network unlisted_package direct_dependency read_truth write_reward reward_daemon state_carry empty_workdir > logs/controls_b.log 2>&1
echo STREAM_B_DONE
