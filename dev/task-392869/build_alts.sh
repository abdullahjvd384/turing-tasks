#!/bin/bash
# Build the two correct alternatives as estimator directories (as run_controls.py packages them for the verifier).
cd "$(dirname "$0")"
for lv in mmpp ar; do
  mkdir -p alt/$lv
  cp ../../tasks/task-392869/solution/estimate.py alt/$lv/ref_core.py
  cp ../../tasks/task-392869/solution/evidence/alternatives.py alt/$lv/alternatives.py
  printf 'import os\nimport sys\n\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nfrom alternatives import main  # noqa: E402\n\nmain("%s")\n' $lv > alt/$lv/estimate.py
done
