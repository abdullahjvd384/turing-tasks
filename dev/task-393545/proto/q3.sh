#!/bin/bash
# jobs lines: <file> <tag> <EFFMODE> <LEVELMODE> [args]; P at a time
cd "$(dirname "$0")"
P=${P:-2}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
xargs -P $P -L 1 bash -c 'f=$0; tag=$1; mode=$2; lev=$3; shift 3; EFFMODE=$mode LEVELMODE=$lev QGRID=${QG:-41} ../../../.venv/Scripts/python.exe est.py --data-dir data/$f --output out/${tag}_$f.json "$@" > out/${tag}_$f.log 2>&1' < "$1"
