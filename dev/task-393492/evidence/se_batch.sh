#!/bin/bash
# two waves of single-threaded SE scans, 4 at a time (8 GB machine)
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 NUMBA_NUM_THREADS=1
for ds in hidden_1 hidden_2 hidden_3 hidden_4; do python se_scan.py se_scan_$ds.jsonl $ds > logs/se_$ds.log 2>&1 & done; wait
for ds in hidden_5 hidden_6; do python se_scan.py se_scan_$ds.jsonl $ds > logs/se_$ds.log 2>&1 & done
python -c "
import sys, json; sys.path.insert(0, '../../../tasks/task-393492/solution'); import estimate as E
r = E.estimate('../../../tasks/task-393492/environment/data/dataset_1'); json.dump(r, open('fixed_answer.json', 'w')); print(r)" > logs/fixed_answer.log 2>&1 &
wait
echo "se batch done"
