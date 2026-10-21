#!/bin/bash
# Grade the controls with the real verifier image from WSL (symlink_truth needs a Linux filesystem),
# in three parallel streams balanced by runtime. usage: bash controls.sh
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393474/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393474
mkdir -p ~/rlerr-controls
cd "$EV"
rm -f control_results_[a-e].json
export CONTROLS_TMP=$HOME/rlerr-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_a.json python3 run_controls.py "$TASK" oracle ignore_suppressed uniform_global session_level > logs/controls_a.log 2>&1 &
CONTROLS_OUT=control_results_b.json python3 run_controls.py "$TASK" mmpp uniform_local global_session > logs/controls_b.log 2>&1 &
CONTROLS_OUT=control_results_c.json python3 run_controls.py "$TASK" smoother_1min smoother_1p5min nop poisson_only fixed_answer crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key string_numbers read_truth symlink_truth write_reward reward_daemon lingering_process state_carry empty_workdir negative_zero > logs/controls_c.log 2>&1 &
wait
echo "controls done"
