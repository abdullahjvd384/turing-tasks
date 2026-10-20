#!/bin/bash
# Re-grade after the contract / working-directory fix (auto review 2026-10-20): stream f = the two
# correct methods, stream g = every fast control (contract, exploits, isolation probes).
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/dev/task-393445/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/tasks/task-393445
mkdir -p ~/taclock-controls
cd "$EV"
export CONTROLS_TMP=$HOME/taclock-controls PYTHONDONTWRITEBYTECODE=1
CONTROLS_OUT=control_results_f.json python3 run_controls.py "$TASK" oracle mmpp > logs/controls_f.log 2>&1 &
sleep 60
CONTROLS_OUT=control_results_g.json python3 run_controls.py "$TASK" empty_workdir negative_zero nop poisson_only fixed_answer crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key string_numbers read_truth symlink_truth write_reward reward_daemon lingering_process state_carry no_offsets global_offset smoother_raw > logs/controls_g.log 2>&1 &
wait
echo "controls f/g done"
