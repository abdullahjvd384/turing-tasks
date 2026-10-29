#!/bin/bash
# Two control streams in the verifier image (image already built); results merged afterwards.
cd "$(dirname "$0")/../../../tasks/task-393492/solution/evidence"
A="comparator naive_etas extrapolated rate_identity nnd_decluster smoother_3d smoother_30d smoother_300d nop fixed_answer permuted_answer read_truth"
B="symlink_truth write_reward reward_daemon extra_key string_value boolean_value negative_zero duplicate_key crash_after_output needs_network unlisted_package direct_dependency lingering_process state_carry empty_workdir"
SKIP_BUILD=1 CONTROLS_OUT=control_results_a.json PYTHONDONTWRITEBYTECODE=1 python run_controls.py ../.. $A > ../../../../dev/task-393492/evidence/logs/controls_a.log 2>&1 &
SKIP_BUILD=1 CONTROLS_OUT=control_results_b.json PYTHONDONTWRITEBYTECODE=1 python run_controls.py ../.. $B > ../../../../dev/task-393492/evidence/logs/controls_b.log 2>&1 &
wait
