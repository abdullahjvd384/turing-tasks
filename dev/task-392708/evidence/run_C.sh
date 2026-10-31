#!/bin/bash
# WSL launcher: final re-grade of every control with the final controls.py (existing verifier image, no rebuild)
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-392708/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392708
cp $TASK/solution/evidence/*.py $TASK/solution/evidence/*.json "$EV/"
cd "$EV"
export CONTROLS_TMP=$HOME/sel392708-controls PYTHONDONTWRITEBYTECODE=1 CONTROLS_OUT=control_results.json SKIP_BUILD=1
mkdir -p "$CONTROLS_TMP"
t0=$(date +%s)
python3 run_controls.py "$TASK" independent nomh ar_level win winint mar nolevel nocoev smoother_auto smoother_s3 smoother_s15 nop poisson_only fixed_answer permuted crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key string_numbers read_truth symlink_truth write_reward reward_daemon lingering_process state_carry empty_workdir negative_zero 2>&1 | tee "$EV/logs/final/controls.log"
echo "CONTROLS DONE $(( $(date +%s) - t0 )) s"
