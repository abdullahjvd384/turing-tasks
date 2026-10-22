#!/bin/bash
# Re-grade the expected-0 crux controls with the final tolerances (TOL_TW 0.17) in a separately tagged image.
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545
mkdir -p ~/bout-controls17
cd "$EV"
docker build -q -t bout-verifier:tol17 "$TASK/tests" > /dev/null || exit 1
docker run --rm bout-verifier:tol17 grep -E "^TOL_" /tests/test_state.py
export CONTROLS_TMP=$HOME/bout-controls17 PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1 BOUT_IMAGE=bout-verifier:tol17
CONTROLS_OUT=control_results_f.json python3 run_controls.py "$TASK" hmm nb_param naive_edges_no_scale fixed_answer > logs/controls_f.log 2>&1 &
CONTROLS_OUT=control_results_g.json python3 run_controls.py "$TASK" geometric viterbi_runs naive_edges nb_dwell > logs/controls_g.log 2>&1 &
wait
echo "controls17 done"
