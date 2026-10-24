#!/bin/bash
cd /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393490/evidence
SKIP_BUILD=1 CONTROLS_OUT=control_results_s3.json python3 run_controls.py /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490 comparator one_path dwell_bell dwell_quad km_deconv fixed_answer permuted nop read_truth write_reward crash_after_output state_carry empty_workdir string_numbers needs_network unlisted_package
