#!/bin/bash
# validation realisations (seed + 1000 k) of every specification: gen_val.sh K...
cd "/c/Users/Abdullah Javed/Desktop/Turing-tasks"
export PYTHONDONTWRITEBYTECODE=1
names="dev/dataset_1 dev/dataset_2 dev/dataset_3 hidden/dataset_1 hidden/dataset_2 hidden/dataset_3 hidden/dataset_4 hidden/dataset_5 hidden/dataset_6"
for k in "$@"; do for n in $names; do echo "$k $n"; done; done | xargs -P 12 -n 2 sh -c '.venv/Scripts/python.exe tasks/task-393448/tests/generate_data.py dev/task-393448/val/k$0_$(echo $1 | tr / _) --only $1 --seed-offset $0 --cause' 2>&1 | grep -v Warn | sort
