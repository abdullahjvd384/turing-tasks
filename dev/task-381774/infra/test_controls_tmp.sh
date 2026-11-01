#!/bin/bash
# Re-run every control on the STAGED copy with the temporary image (mechanics test).
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
I=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-381774/infra
cp /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-381774/solution/evidence/final_validation.sh $I/stage/task/solution/evidence/
cd $I/stage/task/solution/evidence
export CONTROLS_TMP=$HOME/unrec381774-controls PYTHONDONTWRITEBYTECODE=1 CONTROLS_OUT=control_results.json SKIP_BUILD=1 VERIFIER_IMAGE=unrec381774-verifier:tmp
python3 run_controls.py $I/stage/task ${LIST:-oracle empty_workdir negative_zero} > $I/evlogs/controls3.out 2>&1
echo CONTROLS_DONE >> $I/evlogs/controls3.out
