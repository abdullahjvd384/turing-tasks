#!/bin/bash
# Stop stream B (its run_controls.py, PID given) once it has saved mask_lockout and session_level; stream C
# runs the rest. Only this task's processes (command line contains task-393448) and only a container of one of
# the four controls stream C runs (stream A never runs them) are touched.
PID=$1
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393448/evidence
until python3 -c "
import json,sys
try: d=json.load(open('$EV/control_results_v11b.json'))
except Exception: sys.exit(1)
sys.exit(0 if {'mask_lockout','session_level'} <= set(d) else 1)"; do sleep 20; done
args=$(tr '\0' ' ' < /proc/$PID/cmdline 2>/dev/null)
echo "target $PID: $args"
case "$args" in *task-393448*run_controls.py*|*run_controls.py*task-393448*) ;; *) echo "not ours, nothing killed"; exit 1;; esac
kids=$(ps -o pid= --ppid "$PID")
kill "$PID"; for k in $kids; do kill "$k" 2>/dev/null; done
for c in $(docker ps -q); do
    if docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' "$c" | grep -qE "$HOME/bpalarm-controls/bpalarm_controls_[^/ ]+/(mask_session|ignore_lockout|smoother_1min|smoother_1p5min) "; then
        echo "killing stream-B container $c"; docker kill "$c" > /dev/null
    fi
done
echo "stream B stopped after: $(python3 -c "import json;print(list(json.load(open('$EV/control_results_v11b.json'))))")"
