#!/bin/bash
# Grade the controls with the real verifier image from WSL (symlink_truth needs a Linux filesystem),
# in two parallel streams (each container gets 2 CPUs, as in grading). usage: bash controls.sh
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545
mkdir -p ~/bout-controls "$EV/logs"
cd "$EV"
rm -f control_results_[a-e].json
export CONTROLS_TMP=$HOME/bout-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_a.json python3 run_controls.py "$TASK" oracle hmm geometric nb_dwell naive_edges fresh_start no_scale ignore_missing nop fixed_answer > logs/controls_a.log 2>&1 &
CONTROLS_OUT=control_results_b.json python3 run_controls.py "$TASK" comparator param_emis nb_param viterbi_runs naive_edges_no_scale ignore_missing_no_scale crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key string_numbers read_truth symlink_truth write_reward reward_daemon lingering_process state_carry empty_workdir negative_zero > logs/controls_b.log 2>&1 &
wait
echo "controls done"
