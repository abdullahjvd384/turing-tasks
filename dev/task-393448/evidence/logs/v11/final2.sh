#!/bin/bash
# Second final-version pass (after the test.sh / _lock_reward_dir atomic-zero fix and the permuted control):
# rebuild the verifier image, then two streams in parallel.
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393448/evidence
docker build -q -t bpalarm-verifier:local /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393448/tests || exit 1
# pass 1 records were archived in logs/v11/pass1/ before this pass
( SKIP_OFFLINE=1 bash "$EV/final_validation.sh" A > "$EV/logs/v11/streamA2.log" 2>&1
  CONTROLS_OUT=control_results_v11a.json CONTROLS="nop poisson_only fixed_answer permuted crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key string_numbers negative_zero read_truth symlink_truth write_reward reward_daemon lingering_process state_carry empty_workdir" \
      bash "$EV/final_validation.sh" B > "$EV/logs/v11/streamA2b.log" 2>&1 ) &
( sleep 30; CONTROLS_OUT=control_results_v11b.json CONTROLS="full_imputation mmpp mask_lockout session_level mask_session ignore_lockout smoother_1min smoother_1p5min" SKIP_PROBES=1 \
      bash "$EV/final_validation.sh" B > "$EV/logs/v11/streamB2.log" 2>&1 ) &
wait
echo "FINAL2 DONE"
