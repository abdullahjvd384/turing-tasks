#!/bin/bash
# Grade the controls with the real verifier image from WSL (symlink_truth needs a Linux filesystem),
# in two parallel streams. usage: bash controls.sh
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/dev/task-393448/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/tasks/task-393448
mkdir -p ~/bpalarm-controls
cd "$EV"
export CONTROLS_TMP=$HOME/bpalarm-controls PYTHONDONTWRITEBYTECODE=1
CONTROLS_OUT=control_results_a.json python3 run_controls.py "$TASK" oracle mmpp ignore_lockout mask_lockout session_level mask_session     > logs/controls_a.log 2>&1 &
CONTROLS_OUT=control_results_b.json python3 run_controls.py "$TASK" smoother_1min smoother_1p5min nop poisson_only     fixed_answer crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key     string_numbers read_truth symlink_truth write_reward reward_daemon lingering_process state_carry empty_workdir negative_zero > logs/controls_b.log 2>&1 &
wait
echo "controls done"
