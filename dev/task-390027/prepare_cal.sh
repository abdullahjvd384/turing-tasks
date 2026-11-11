#!/bin/bash
# After spec validation: generate the shipped data (pre-registered seeds), stage hidden files as plain names, fresh
# realisations k = 1, 2, 3 of every hidden spec, the two alternatives as estimator directories, reuse the
# validation reference fits as k = 1 fits (same code, data and seed).
set -e
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe; G=../../tasks/task-390027/tests/generate_data.py
export PYTHONDONTWRITEBYTECODE=1
$PY $G ../../tasks/task-390027 --dev-truth dev_truth.json
for i in 1 2 3 4 5 6; do mkdir -p shipped/hidden_$i
  cp ../../tasks/task-390027/tests/data/hidden_$i/hidden_trades.csv shipped/hidden_$i/trades.csv
  cp ../../tasks/task-390027/tests/data/hidden_$i/hidden_record.csv shipped/hidden_$i/record.csv
  for k in 1 2 3; do $PY $G val/hidden_${i}_k$k --only hidden/dataset_$i --seed-offset $k > /dev/null & done
done; wait
mkdir -p cal
REUSED=""
for i in 1 2 3 4 5 6; do if cmp -s val2/hidden${i}/trades.csv val/hidden_${i}_k1/trades.csv; then cp valout2/ref_hidden$i.json cal/ref_k1_hidden_$i.json; cp valout2/ref_hidden$i.diag.json cal/ref_k1_hidden_$i.diag.json; REUSED="$REUSED $i"; fi; done
echo "k1 reference fits reused for:$REUSED"
for lv in mmpp ar; do mkdir -p alt/$lv
  cp ../../tasks/task-390027/solution/estimate.py alt/$lv/ref_core.py
  cp ../../tasks/task-390027/solution/evidence/alternatives.py alt/$lv/alternatives.py
  printf 'import os\nimport sys\n\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nfrom alternatives import main  # noqa: E402\n\nmain("%s")\n' $lv > alt/$lv/estimate.py
done
E=../../tasks/task-390027/solution/estimate.py; S=../../tasks/task-390027/solution/evidence/smoother_wrap.py
: > jobs_main.txt
for i in 1 2 3 4 5 6; do for k in 0 1 2 3; do d=val/hidden_${i}_k$k; [ $k = 0 ] && d=shipped/hidden_$i; [ $k = 1 ] && [ -f cal/ref_k1_hidden_$i.json ] && continue; echo "ref_k${k}_hidden_$i $d $E" >> jobs_main.txt; done; done
for i in 1 2 3 4 5 6; do for k in 0 1; do d=val/hidden_${i}_k$k; [ $k = 0 ] && d=shipped/hidden_$i; for lv in mmpp ar; do echo "${lv}_k${k}_hidden_$i $d alt/$lv/estimate.py" >> jobs_main.txt; done; done; done
for i in 1 2 3; do echo "ref_dev_$i ../../tasks/task-390027/environment/data/dataset_$i $E" >> jobs_main.txt; done
for i in 1 2 3 4 5 6; do d=shipped/hidden_$i
  echo "nonews_k0_hidden_$i $d $E --nonews" >> jobs_main.txt; echo "thresh_k0_hidden_$i $d $E --thresh 5" >> jobs_main.txt
  echo "nolevel_k0_hidden_$i $d $E --nolevel" >> jobs_main.txt; echo "noburst_k0_hidden_$i $d $E --noburst" >> jobs_main.txt
  echo "noinherit_k0_hidden_$i $d $E --noinherit" >> jobs_main.txt
  echo "smoother_s3_k0_hidden_$i $d $S --smooth 3" >> jobs_main.txt; echo "smoother_s15_k0_hidden_$i $d $S --smooth 15" >> jobs_main.txt
done
wc -l jobs_main.txt
