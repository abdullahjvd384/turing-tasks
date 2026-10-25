#!/bin/bash
# Replayed science controls, answer/contract/exploit controls and isolation probes in the verifier image.
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490/solution/evidence
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490
L=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393490/evidence/logs
export CONTROLS_TMP=/tmp
SKIP_BUILD=1 CONTROLS_OUT=control_results_b.json python3 "$EV/run_controls.py" "$T" comparator bell dhs \
    histogram_constant_D msm_025 msm_050 v1_method quenched annealed no_exposure nop fixed_answer permuted_answer \
    read_truth symlink_truth write_reward reward_daemon extra_key string_numbers duplicate_key crash_after_output \
    needs_network unlisted_package direct_dependency infinite_value lingering_process state_carry empty_workdir \
    > "$L/controls_b_v2.log" 2>&1
echo REPLAY_DONE
