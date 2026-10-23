#!/bin/bash
cd /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-382876/evidence
docker info >/dev/null 2>&1; docker info >/dev/null 2>&1
CTRL_OUT=control_results_l2fix_1.json bash lane.sh oracle nop duplicate_key extra_key string_numbers crash_after_output fixed_answer read_truth symlink_truth write_reward reward_daemon > logs/controls_l2fix_1.log 2>&1 &
sleep 60
CTRL_OUT=control_results_l2fix_2.json bash lane.sh unlisted_package direct_dependency empty_workdir needs_network lingering_process state_carry flat_risk hist_density > logs/controls_l2fix_2.log 2>&1 &
wait
echo LANES DONE
