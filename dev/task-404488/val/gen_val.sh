#!/bin/bash
# validation realisations (seed + 1000 k) of the shipped specifications; never the shipped files themselves
cd "$(dirname "$0")"
PY=../../../.venv/Scripts/python.exe
export PYTHONDONTWRITEBYTECODE=1
K=${1:-1}
for kind_n in dev:1 dev:2 dev:3 hidden:1 hidden:2 hidden:3 hidden:4 hidden:5 hidden:6; do
  kind=${kind_n%%:*}; n=${kind_n##*:}
  $PY ../../../tasks/task-404488/tests/generate_data.py k${K}_${kind}_${n} --only $kind/dataset_$n --seed-offset $K > /dev/null &
  while [ $(jobs -r | wc -l) -ge 4 ]; do sleep 2; done
done
wait
