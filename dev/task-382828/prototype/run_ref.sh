#!/bin/bash
cd "/c/Users/abdul/OneDrive/Desktop/TB-tasks"
export PYTHONDONTWRITEBYTECODE=1
for g in "$@"; do
  d=.calib_tmp/xi382828/data_v0/dev/$g; [ -d "$d" ] || d=.calib_tmp/xi382828/data_v0/hidden/$g
  if [ -f "$d/hidden_depths.csv" ]; then mkdir -p .calib_tmp/xi382828/tmp_$g; cp "$d/hidden_depths.csv" .calib_tmp/xi382828/tmp_$g/depths.csv; d=.calib_tmp/xi382828/tmp_$g; fi
  s=$(date +%s); ./.venv/Scripts/python.exe tasks/task-382828/solution/estimate.py --data-dir "$d" --output .calib_tmp/xi382828/ref_$g.json --verbose 2> .calib_tmp/xi382828/ref_$g.log; echo "$g $(cat .calib_tmp/xi382828/ref_$g.json) $(( $(date +%s) - s )) s" >> .calib_tmp/xi382828/ref_runs.log
done
