#!/bin/bash
# Every replayed and probe control in the real verifier image (after answers.json exists): stream B in Docker.
set -u
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-394683
L=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-394683/evidence/logs
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 10; done
docker build -q -t transit-verifier:local "$T/tests" >/dev/null && echo BUILD_OK
CONTROLS_TMP=/tmp SKIP_BUILD=1 CONTROLS_OUT=control_results_b.json python3 "$T/solution/evidence/run_controls.py" "$T" \
    comparator ade_fit static_mixture scale_dependent ballistic_scaling nop fixed_answer permuted_answer \
    read_truth symlink_truth write_reward reward_daemon extra_key string_value boolean_value negative_zero duplicate_key \
    unordered crash_after_output needs_network unlisted_package direct_dependency lingering_process state_carry \
    empty_workdir > "$L/controls_b.log" 2>&1
echo REPLAY_DONE
