#!/bin/bash
# Build the estimator directories of the two correct alternatives (as they are run live in the verifier).
cd "$(dirname "$0")"
T=../../tasks/task-382876/solution
for lv in mmpp ar; do
  d=alt/$lv; rm -rf $d; mkdir -p $d
  cp $T/estimate.py $d/ref_core.py; cp $T/evidence/alternatives.py $d/alternatives.py
  printf 'import os, sys\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport alternatives\n\nalternatives.main("%s")\n' $lv > $d/estimate.py
done
