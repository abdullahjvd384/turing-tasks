#!/bin/bash
# Grade the v4 controls with the real verifier image from WSL, in two parallel streams (2 CPUs each, as in grading).
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545
mkdir -p ~/bout-controls "$EV/logs"
cd "$EV"
rm -f control_results_[a-g].json
export CONTROLS_TMP=$HOME/bout-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_a.json python3 run_controls.py "$TASK" oracle pooled ratio frailty_naive nop fixed_answer crash_after_output needs_network unlisted_package direct_dependency extra_key > logs/controls_a.log 2>&1 &
CONTROLS_OUT=control_results_b.json python3 run_controls.py "$TASK" comparator viterbi hmm duplicate_key string_numbers read_truth symlink_truth write_reward reward_daemon lingering_process state_carry empty_workdir negative_zero > logs/controls_b.log 2>&1 &
wait
echo "controls done"
