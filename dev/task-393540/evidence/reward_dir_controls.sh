#!/bin/bash
# Re-grade the reward-channel controls after porting the root-only (0700) reward directory (L2 review 485068 fix,
# 2026-10-22). Builds the verifier image from the current folder, then runs the exit-path isolation probe.
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393540/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393540
cd "$EV"
export CONTROLS_TMP=$HOME/bperr-controls PYTHONDONTWRITEBYTECODE=1 CONTROLS_OUT=control_results_rewarddir.json
mkdir -p "$CONTROLS_TMP"
python3 run_controls.py "$TASK" nop write_reward reward_daemon read_truth crash_after_output 2>&1
echo "== isolation"
docker run --rm --network none -v "$EV:/check:ro" bperr-verifier:local python3 /check/isolation_check.py > "$EV/logs/isolation_check.log" 2>&1
echo "isolation exit $?"; tail -3 "$EV/logs/isolation_check.log"
echo "ALL DONE"
