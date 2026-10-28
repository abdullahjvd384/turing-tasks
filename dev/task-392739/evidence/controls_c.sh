#!/bin/bash
# Grade the generic smoother controls (replay) in the verifier image.
EV=$(cd "$(dirname "$0")" && pwd)
TASK=$(cd "$EV/../../../tasks/task-392739" && pwd)
export PYTHONDONTWRITEBYTECODE=1 CONTROLS_OUT=control_results_c.json
python3 "$TASK/solution/evidence/run_controls.py" "$TASK" smoother_7d smoother_15d smoother_20d smoother_30d smoother_45d
