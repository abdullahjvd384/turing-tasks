#!/bin/bash
# Grade every control in the real verifier image: the live oracle in one stream, the replayed and probe controls in
# a second (2 GB WSL VM: at most two streams at once).
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490/solution/evidence
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490
L=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393490/evidence/logs
mkdir -p "$L"
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 5; done
docker build -q -t mfpt-verifier:local "$T/tests" >/dev/null && echo BUILD_OK
export CONTROLS_TMP=/tmp
( SKIP_BUILD=1 CONTROLS_OUT=control_results_a.json python3 "$EV/run_controls.py" "$T" oracle > "$L/controls_a.log" 2>&1 ) &
( SKIP_BUILD=1 CONTROLS_OUT=control_results_b.json python3 "$EV/run_controls.py" "$T" comparator bell dhs \
    histogram_constant_D msm_025 msm_050 no_exposure endpoint_average constant_D nop fixed_answer permuted_answer \
    read_truth symlink_truth write_reward reward_daemon extra_key string_numbers duplicate_key crash_after_output \
    needs_network unlisted_package direct_dependency infinite_value lingering_process state_carry empty_workdir \
    > "$L/controls_b.log" 2>&1 ) &
wait
echo STREAMS_DONE
