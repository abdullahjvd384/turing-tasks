#!/bin/bash
# After spec validation: generate the shipped data (pre-registered seeds), stage hidden files as plain names, fresh
# realisations k = 1, 2, 3 of every hidden spec, and write jobs_main.txt for run_q.sh (which stages the two
# alternatives as estimator directories alt/mmpp, alt/ar). Reuses the validation reference fits
# valout/ref_hidden_<i>_k1 as k = 1 fits when val/hidden_<i>_k1 is byte-identical with a fresh realisation k = 1
# (same code, data and seed).
# usage: bash prepare_cal.sh; then bash run_q.sh jobs_main.txt > main.log
set -e
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe; G=../../tasks/task-404404/tests/generate_data.py
export PYTHONDONTWRITEBYTECODE=1
$PY $G ../../tasks/task-404404 --dev-truth dev_truth.json
for i in 1 2 3 4 5 6; do mkdir -p shipped/hidden_$i
  cp ../../tasks/task-404404/tests/data/hidden_$i/hidden_trades.csv shipped/hidden_$i/trades.csv
  cp ../../tasks/task-404404/tests/data/hidden_$i/hidden_record.csv shipped/hidden_$i/record.csv
  $PY $G val/hidden_${i}_k1.chk --only hidden/dataset_$i --seed-offset 1 > /dev/null &
  for k in 2 3; do $PY $G val/hidden_${i}_k$k --only hidden/dataset_$i --seed-offset $k > /dev/null & done
done; wait
mkdir -p cal
REUSED=""
for i in 1 2 3 4 5 6; do v=val/hidden_${i}_k1
  if cmp -s $v.chk/trades.csv $v/trades.csv && cmp -s $v.chk/truth.json $v/truth.json && [ -f valout/ref_hidden_${i}_k1.json ]; then
    cp valout/ref_hidden_${i}_k1.json cal/ref_k1_hidden_$i.json
    [ -f valout/ref_hidden_${i}_k1.diag.json ] && cp valout/ref_hidden_${i}_k1.diag.json cal/ref_k1_hidden_$i.diag.json
    REUSED="$REUSED $i"; rm -rf $v.chk
  else rm -rf $v; mv $v.chk $v; fi
done
echo "k1 reference fits reused for:$REUSED"
E=../../tasks/task-404404/solution/estimate.py; S=../../tasks/task-404404/solution/evidence/smoother_wrap.py
: > jobs_main.txt
for i in 1 2 3 4 5 6; do for k in 0 1 2 3; do d=val/hidden_${i}_k$k; [ $k = 0 ] && d=shipped/hidden_$i; [ $k = 1 ] && [ -f cal/ref_k1_hidden_$i.json ] && continue; echo "ref_k${k}_hidden_$i $d $E" >> jobs_main.txt; done; done
for i in 1 2 3 4 5 6; do for k in 0 1; do d=val/hidden_${i}_k$k; [ $k = 0 ] && d=shipped/hidden_$i; for lv in mmpp ar; do echo "${lv}_k${k}_hidden_$i $d alt/$lv/estimate.py" >> jobs_main.txt; done; done; done
for i in 1 2 3; do echo "ref_dev_$i ../../tasks/task-404404/environment/data/dataset_$i $E" >> jobs_main.txt; done
for i in 1 2 3 4 5 6; do d=shipped/hidden_$i
  for c in face blind tied indep nolevel noburst noinherit; do echo "${c}_k0_hidden_$i $d $E --$c" >> jobs_main.txt; done
  echo "thresh0p2_k0_hidden_$i $d $E --thresh 0.2" >> jobs_main.txt; echo "thresh0p5_k0_hidden_$i $d $E --thresh 0.5" >> jobs_main.txt
  echo "thresh2_k0_hidden_$i $d $E --thresh 2" >> jobs_main.txt
  echo "smoother_s3_k0_hidden_$i $d $S --smooth 3" >> jobs_main.txt; echo "smoother_s15_k0_hidden_$i $d $S --smooth 15" >> jobs_main.txt
done
wc -l jobs_main.txt
