#!/bin/bash
cd /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393490/evidence
CONTROLS_OUT=control_results_quick.json python3 run_controls.py /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490 nop read_truth symlink_truth write_reward reward_daemon needs_network
