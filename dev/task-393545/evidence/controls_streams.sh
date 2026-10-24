#!/bin/bash
# Grade every control in the real verifier image, two streams (2 GB WSL VM: at most two at once).
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545/solution/evidence
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545
L=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/evidence/logs
mkdir -p "$L"
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 5; done
docker build -q -t fleet-verifier:local "$T/tests" >/dev/null && echo BUILD_OK
export CONTROLS_TMP=/tmp
[ -n "${WITH_ORACLE:-}" ] && ( SKIP_BUILD=1 CONTROLS_OUT=control_results_a.json python3 "$EV/run_controls.py" "$T" oracle > "$L/controls_a.log" 2>&1 ) &
( SKIP_BUILD=1 CONTROLS_OUT=control_results_b.json python3 "$EV/run_controls.py" "$T" comparator myopic surprise one_cost \
    beta_095 beta_099 quadratic_cost reduced_form_6 reduced_form_10 nop fixed_answer permuted_answer read_truth \
    symlink_truth write_reward reward_daemon extra_key string_numbers duplicate_key crash_after_output needs_network \
    unlisted_package direct_dependency below_minus_one lingering_process state_carry empty_workdir \
    > "$L/controls_b.log" 2>&1 ) &
wait
echo STREAMS_DONE
