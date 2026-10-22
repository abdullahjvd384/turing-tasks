#!/bin/bash
# Grade the controls with the real verifier image from WSL (symlink_truth needs a Linux filesystem),
# in two parallel streams of 2 CPUs each (4-core machine). usage: bash controls.sh
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393492/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393492
mkdir -p ~/clinic-controls
cd "$EV"
docker build -q -t clinic-verifier:local "$TASK/tests"
rm -f control_results_[a-e].json
export CONTROLS_TMP=$HOME/clinic-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_a.json python3 run_controls.py "$TASK" oracle ignore_visits const_g no_misclass naive_counts nop fixed_answer crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key > logs/controls_a.log 2>&1 &
CONTROLS_OUT=control_results_b.json python3 run_controls.py "$TASK" comparator weibull_g msm_plain const_g_no_misclass string_numbers read_truth symlink_truth write_reward reward_daemon lingering_process state_carry empty_workdir negative_zero underflow_zero > logs/controls_b.log 2>&1 &
wait
echo "controls done"
