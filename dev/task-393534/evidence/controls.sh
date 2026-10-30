#!/bin/bash
# Grade the controls with the real verifier image from WSL (symlink_truth needs a Linux filesystem),
# in two parallel streams (the 2 GB Docker VM holds two verifier containers). usage: bash controls.sh
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393534/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393534
mkdir -p ~/grid-controls
cd "$EV"
rm -f control_results_a.json control_results_b.json
export CONTROLS_TMP=$HOME/grid-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_a.json python3 run_controls.py "$TASK" oracle plain censor2 meanfield nolevel hourblocks smoother_s3 smoother_s15 independent ar_level exact_variant > logs/controls_a.log 2>&1 &
CONTROLS_OUT=control_results_b.json python3 run_controls.py "$TASK" nop poisson_only fixed_answer permuted crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key string_numbers read_truth symlink_truth write_reward reward_daemon lingering_process state_carry empty_workdir negative_zero > logs/controls_b.log 2>&1 &
wait
echo "controls done"
