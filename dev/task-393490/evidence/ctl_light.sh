#!/bin/bash
cd /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393490/evidence
SKIP_BUILD=1 CONTROLS_OUT=control_results_light.json python3 run_controls.py /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490 \
  fixed_answer extra_key string_numbers duplicate_key crash_after_output unlisted_package direct_dependency negative_zero \
  underflow_zero lingering_process state_carry empty_workdir dwell_bell dwell_dhs dwell_quad hist_km km_deconv
