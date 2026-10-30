#!/bin/bash
# Detach stream A's chained tail (the B-part after the determinism runs) so it can run now as stream D.
P=4894
args=$(tr '\0' ' ' < /proc/$P/cmdline 2>/dev/null); kids=$(ps -o pid=,args= --ppid $P)
echo "subshell $P: $args"; echo "children: $kids"
case "$args" in *task-393448/evidence/logs/v11/final2.sh*) ;; *) echo "not ours"; exit 1;; esac
echo "$kids" | grep -q "task-393448/evidence/final_validation.sh A" || { echo "unexpected children"; exit 1; }
kill $P && echo "chain subshell $P stopped (final_validation.sh A keeps running)"
