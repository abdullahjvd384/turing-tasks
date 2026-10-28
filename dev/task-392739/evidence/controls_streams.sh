#!/bin/bash
# Grade every control in the real verifier image, in two streams (the live oracle; everything else).
# usage (WSL): bash controls_streams.sh
set -u
EV=$(cd "$(dirname "$0")" && pwd)
TASK=$(cd "$EV/../../../tasks/task-392739" && pwd)
RC="$TASK/solution/evidence/run_controls.py"
mkdir -p "$EV/logs"
docker build -q -t outbreak-verifier:local "$TASK/tests" || exit 1
export SKIP_BUILD=1 PYTHONDONTWRITEBYTECODE=1
CONTROLS_OUT=control_results_a.json python3 "$RC" "$TASK" oracle > "$EV/logs/controls_a.log" 2>&1 &
CONTROLS_OUT=control_results_b.json python3 "$RC" "$TASK" comparator naive_hawkes rescaled_naive detected_parents \
  tracing_ignored nop fixed_answer permuted_answer read_truth write_reward reward_daemon symlink_truth extra_key \
  string_value boolean_value negative_zero duplicate_key crash_after_output needs_network unlisted_package \
  direct_dependency lingering_process state_carry empty_workdir > "$EV/logs/controls_b.log" 2>&1 &
wait
cat "$EV/logs/controls_a.log" "$EV/logs/controls_b.log"
