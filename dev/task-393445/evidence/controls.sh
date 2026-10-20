#!/bin/bash
# Grade the controls with the real verifier image from WSL (symlink_truth needs a Linux filesystem),
# in two parallel streams. usage: bash controls.sh
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/dev/task-393445/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/tasks/task-393445
mkdir -p ~/taclock-controls
cd "$EV"
export CONTROLS_TMP=$HOME/taclock-controls PYTHONDONTWRITEBYTECODE=1
CONTROLS_OUT=control_results_a.json python3 run_controls.py "$TASK" oracle mmpp no_offsets global_offset smoother_raw     > logs/controls_a.log 2>&1 &
CONTROLS_OUT=control_results_b.json python3 run_controls.py "$TASK" smoother_1min smoother_1p5min smoother_2min smoother_6min nop poisson_only     fixed_answer crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key     string_numbers read_truth symlink_truth write_reward reward_daemon lingering_process state_carry     > logs/controls_b.log 2>&1 &
wait
echo "controls done"
