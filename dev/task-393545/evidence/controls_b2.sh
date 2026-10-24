#!/bin/bash
# Replayed science controls, answer controls, exploits and isolation probes in the verifier image (second stream).
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545/solution/evidence
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545
L=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/evidence/logs
export CONTROLS_TMP=/tmp
SKIP_BUILD=1 CONTROLS_OUT=control_results_b.json python3 "$EV/run_controls.py" "$T" comparator myopic one_cost \
    quadratic_cost reduced_form_6 reduced_form_10 nop fixed_answer permuted_answer read_truth symlink_truth write_reward \
    reward_daemon extra_key string_numbers duplicate_key crash_after_output needs_network unlisted_package \
    direct_dependency below_minus_one lingering_process state_carry empty_workdir > "$L/controls_b2.log" 2>&1
echo STREAM_B_DONE
