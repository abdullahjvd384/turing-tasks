#!/bin/bash
# grade the science controls and correct alternatives (replay) in the verifier image, separate results file
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
cd /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/evidence
export CONTROLS_TMP=$HOME/synapse393545-controls-sci PYTHONDONTWRITEBYTECODE=1 CONTROLS_OUT=control_results_sci.json SKIP_BUILD=1
mkdir -p "$CONTROLS_TMP"
python3 run_controls.py /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545 independent ar_level noeff nolevel rho_capped tm renewal smoother_diag smoother_s2 smoother_s8
echo "SCI DONE"
