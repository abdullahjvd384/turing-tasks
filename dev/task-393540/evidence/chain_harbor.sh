#!/bin/bash
# Start Harbor oracle + nop as soon as the oracle and mmpp re-runs have written their results.
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393540/evidence
until [ -f "$EV/control_results_e.json" ] && [ -f "$EV/control_results_f.json" ]; do sleep 20; done
echo "reruns e+f done at $(date), starting Harbor"
bash "$EV/harbor.sh"
