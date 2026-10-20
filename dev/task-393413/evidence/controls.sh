#!/bin/bash
# Grade the controls with the real verifier image from WSL (symlink_truth needs a Linux filesystem),
# in two parallel streams. usage: bash controls.sh
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393413/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393413
mkdir -p ~/tsalert-controls
cd "$EV"
export CONTROLS_TMP=$HOME/tsalert-controls PYTHONDONTWRITEBYTECODE=1
CONTROLS_OUT=control_results_a.json python3 run_controls.py "$TASK" oracle mmpp jitter_times fixed_labels drop_unmapped \
    > logs/controls_a.log 2>&1 &
CONTROLS_OUT=control_results_b.json python3 run_controls.py "$TASK" smoother_1min smoother_1p5min nop poisson_only \
    fixed_answer crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key \
    string_numbers read_truth symlink_truth write_reward reward_daemon lingering_process state_carry \
    > logs/controls_b.log 2>&1 &
wait
echo "controls done"
