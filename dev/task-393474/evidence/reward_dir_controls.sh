#!/bin/bash
# Re-grade the reward-channel controls after porting the root-only (0700) reward directory (L2 review 496983 fix,
# 2026-10-27). Builds the verifier image from the current folder, then runs the exit-path isolation probe.
# Run from WSL when `powershell -File dev/shared/docker_precheck.ps1` is READY and `docker info` answers.
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393474/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393474
cd "$EV"
export CONTROLS_TMP=$HOME/rlerr-controls PYTHONDONTWRITEBYTECODE=1 CONTROLS_OUT=control_results_rewarddir.json
mkdir -p "$CONTROLS_TMP"
python3 run_controls.py "$TASK" nop write_reward reward_daemon read_truth crash_after_output 2>&1
echo "== isolation"
docker run --rm --network none -v "$EV:/check:ro" rlerr-verifier:local python3 /check/isolation_check.py > "$EV/logs/isolation_check_rewarddir.log" 2>&1
echo "isolation exit $?"; tail -3 "$EV/logs/isolation_check_rewarddir.log"
echo "ALL DONE"
