#!/bin/bash
# usage: run2.sh <file> <tag> [extra args]  -> out/<tag>_<file>.json
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
f=$1; tag=$2; shift 2
../../../.venv/Scripts/python.exe est.py --data-dir data/$f --output out/${tag}_$f.json "$@" > out/${tag}_$f.log 2>&1
