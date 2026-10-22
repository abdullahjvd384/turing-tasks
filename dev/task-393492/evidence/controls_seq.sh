#!/bin/bash
set -u
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393492/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393492
mkdir -p ~/clinic-controls
cd "$EV"
# peak memory of the verifier containers, sampled every 2 s
( while true; do docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' 2>/dev/null | grep -v lamp >> logs/mem_samples.log; sleep 2; done ) &
MON=$!
export CONTROLS_TMP=$HOME/clinic-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
CONTROLS_OUT=control_results_a.json python3 run_controls.py "$TASK" oracle v1_method no_urgent homog fixed_answer gamma_no_urgent ignore_visits no_misclass > logs/controls_a.log 2>&1
kill $MON
echo "controls seq done"
