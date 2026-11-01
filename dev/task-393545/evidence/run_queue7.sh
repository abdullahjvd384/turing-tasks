#!/bin/bash
# Fit queue. Job lines: <method> <k> <dataset>   (k = 0: shipped suite, 1: fresh realisation, dev: development)
# Output: cal/<method>_k<k>_<dataset>.json ; P jobs at a time. Kill only this queue's own PIDs.
cd "$(dirname "$0")/.."
P=${P:-3}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=../../.venv/Scripts/python.exe
run() {
  m=$1; k=$2; ds=$3; dir=stage/k$k/$ds; [ "$k" = dev ] && dir=stage/dev/$ds
  out=cal/${m}_k${k}_${ds}.json; [ -s "$out" ] && return 0
  case $m in
    ref)     cmd="$PY ../../tasks/task-393545/solution/estimate.py" ;;
    comp)    cmd="env EFFMODE=product LEVELMODE=ar1 QGRID=31 $PY evidence/variants.py" ;;
    arlevel) cmd="env EFFMODE=classes LEVELMODE=ar1 QGRID=31 $PY evidence/variants.py" ;;
    noeff)   cmd="$PY evidence/variants.py --no-eff" ;;
    nolevel) cmd="env QGRID=1 $PY evidence/variants.py" ;;
    tm)      cmd="env EFFMODE=tm $PY evidence/variants.py" ;;
    renewal) cmd="env EFFMODE=renewal $PY evidence/variants.py" ;;
    smoothdiag) cmd="$PY evidence/smoother_gpt.py" ;;
    smooth2) cmd="$PY evidence/smoother_gpt.py --smooth 2" ;;
    smooth8) cmd="$PY evidence/smoother_gpt.py --smooth 8" ;;
    *) echo "unknown $m"; return 1 ;;
  esac
  s=$(date +%s)
  for try in 1 2; do
    $cmd --data-dir $dir --output $out.tmp > cal/${m}_k${k}_${ds}.log 2>&1 && mv $out.tmp $out && break
  done
  echo "$m k$k $ds $(( $(date +%s) - s ))s $( [ -s $out ] && echo ok || echo FAIL)"
}
export -f run; export PY
xargs -P $P -L 1 bash -c 'run "$0" "$1" "$2"' < "$1"
