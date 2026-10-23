#!/bin/bash
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393534/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393534
mkdir -p ~/smfret-controls
cd "$EV"
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 5; done
export CONTROLS_TMP=$HOME/smfret-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_light.json python3 run_controls.py "$TASK" nop extra_key string_numbers duplicate_key crash_after_output needs_network unlisted_package direct_dependency negative_zero underflow_zero read_truth symlink_truth write_reward reward_daemon lingering_process state_carry empty_workdir > logs/controls_light.log 2>&1
echo "controls light done"
