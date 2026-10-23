#!/bin/bash
# usage: run_controls.sh <name>...   (run inside WSL; grades each control with the real verifier image)
# Expected rewards live in expected.txt ("name expected").
set -u
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545
CTRL=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/controls
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/evidence
RUNS=$HOME/amrc-runs
mkdir -p $RUNS $EV/logs
for name in "$@"; do
  d=$RUNS/solver_$name; rm -rf $d $RUNS/logs_$name; mkdir -p $d $RUNS/logs_$name
  case $name in
    oracle) cp $TASK/solution/amr_poisson3d.py $TASK/solution/geom3d.py $TASK/solution/field3d.py $d/ ;;
    baseline_shipped) cp $TASK/environment/solver/amr_poisson3d.py $d/ ;;
    *) if [ -f $CTRL/gen/$name/amr_poisson3d.py ]; then cp $CTRL/gen/$name/amr_poisson3d.py $d/;
       else cp $CTRL/wrappers/$name.py $d/amr_poisson3d.py; cp $TASK/solution/amr_poisson3d.py $d/ref_impl.py; fi; cp $TASK/solution/geom3d.py $TASK/solution/field3d.py $d/ ;;
  esac
  chmod 755 $d; chmod 644 $d/*
  start=$(date +%s)
  docker run --rm --cpus=1 --memory=4096m --network=none \
    -v $d:/root/solver:ro -v $RUNS/logs_$name:/logs/verifier amrc-verifier:local bash /tests/test.sh \
    > $EV/logs/control_$name.log 2>&1
  rc=$?
  reward=$(cat $RUNS/logs_$name/reward.txt 2>/dev/null || echo none)
  cp $RUNS/logs_$name/runs.json $EV/logs/runs_$name.json 2>/dev/null
  echo "$name reward=$reward exit=$rc seconds=$(( $(date +%s) - start ))" | tee -a $EV/logs/controls_summary.txt
done
