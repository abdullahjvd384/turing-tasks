#!/bin/bash
cd /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393490/evidence
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490
SKIP_BUILD=1 CONTROLS_OUT=control_results_s2.json python3 run_controls.py $T comparator oracle
SKIP_BUILD=1 CONTROLS_OUT=control_results_s2.json python3 run_controls.py $T nop read_truth symlink_truth write_reward reward_daemon needs_network \
  fixed_answer extra_key string_numbers duplicate_key crash_after_output unlisted_package direct_dependency negative_zero \
  underflow_zero lingering_process state_carry empty_workdir dwell_bell dwell_dhs dwell_quad hist_km km_deconv
