#!/bin/bash
# Stream B of the real-verifier controls (smoother widths, exploits, isolation probes), run from WSL.
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/dev/task-393445/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/tasks/task-393445
mkdir -p ~/taclock-controls
cd "$EV"
export CONTROLS_TMP=$HOME/taclock-controls PYTHONDONTWRITEBYTECODE=1
CONTROLS_OUT=control_results_b.json python3 run_controls.py "$TASK" nop poisson_only fixed_answer crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key string_numbers read_truth symlink_truth write_reward reward_daemon lingering_process state_carry smoother_1min smoother_1p5min smoother_2min smoother_6min > logs/controls_b.log 2>&1
echo "stream b done"
