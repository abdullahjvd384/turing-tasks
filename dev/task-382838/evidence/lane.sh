#!/bin/bash
# usage (WSL): bash lane.sh <lane> control ...   -> control_results_v6_<lane>.json, logs/lane_<lane>.log
cd /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-382838/evidence
L=$1; shift
CTRL_OUT=control_results_v6_$L.json bash controls.sh "$@" > logs/lane_$L.log 2>&1
echo "LANE $L DONE" >> logs/lane_$L.log
