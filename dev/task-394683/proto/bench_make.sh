#!/bin/bash
# writes bench/<spec>_k<K>/ (trades.csv, record.csv, truth.json) for every spec, K = 0 (shipped) and 1 (fresh)
G=../../../tasks/task-394683/tests/generate_data.py
PY=../../../.venv/Scripts/python.exe
for s in dev/dataset_1 dev/dataset_2 dev/dataset_3 hidden/dataset_1 hidden/dataset_2 hidden/dataset_3 hidden/dataset_4 hidden/dataset_5 hidden/dataset_6; do
  n=$(echo $s | sed 's/dev\/dataset_/d/; s/hidden\/dataset_/h/')
  for k in 0 1; do $PY $G bench/${n}_k$k --only $s --seed-offset $k > /dev/null & done
done
wait
