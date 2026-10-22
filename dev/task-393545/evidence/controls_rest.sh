#!/bin/bash
# Grade the remaining v4 controls (everything except oracle and comparator, already graded) with the final verifier,
# two parallel streams; results in control_results_c.json / _d.json (a/b hold oracle / comparator).
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545
mkdir -p ~/bout-controls "$EV/logs"
cd "$EV"
rm -f control_results_c.json control_results_d.json
export CONTROLS_TMP=$HOME/bout-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_c.json python3 run_controls.py "$TASK" pooled frailty_naive nop fixed_answer crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key string_numbers > logs/controls_c.log 2>&1 &
CONTROLS_OUT=control_results_d.json python3 run_controls.py "$TASK" ratio viterbi hmm read_truth symlink_truth write_reward reward_daemon lingering_process state_carry empty_workdir negative_zero > logs/controls_d.log 2>&1 &
wait
echo "controls rest done"
