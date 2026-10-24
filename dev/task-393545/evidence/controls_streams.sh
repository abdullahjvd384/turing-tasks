#!/bin/bash
# Two verifier streams (each container: 2 CPUs, 4096 MB, no network), results merged by run_controls.py.
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545
mkdir -p ~/panel-controls-a ~/panel-controls-b
cd "$EV"
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 5; done
docker build -q -t panel-verifier:local "$TASK/tests" && echo BUILD_OK
export PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
( CONTROLS_TMP=$HOME/panel-controls-a CONTROLS_OUT=control_results_a.json python3 run_controls.py "$TASK"     oracle comparator no_misclass w_two_state lingering_process > logs/controls_a.log 2>&1 ) &
( CONTROLS_TMP=$HOME/panel-controls-b CONTROLS_OUT=control_results_b.json python3 run_controls.py "$TASK" verified_patch wooldridge no_persistence pooled_logit local_level_2 local_level_8 nop extra_key string_numbers duplicate_key crash_after_output needs_network unlisted_package direct_dependency delta_above_one read_truth symlink_truth write_reward reward_daemon fixed_answer state_carry empty_workdir > logs/controls_b.log 2>&1 ) &
wait
echo CONTROLS_DONE
