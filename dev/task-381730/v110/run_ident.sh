#!/bin/bash
cd "$(dirname "$0")/../../../tasks/task-381730/solution/evidence"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../../../.venv/Scripts/python.exe
$PY identifiability.py > ../../../../dev/task-381730/v110/ident_unrestricted.log 2>&1 &
$PY identifiability.py --restrict 420 2 > ../../../../dev/task-381730/v110/ident_restrict.log 2>&1 &
$PY identifiability.py --restrict 420 2 --kernel-bounds > ../../../../dev/task-381730/v110/ident_restrict_kb.log 2>&1 &
wait
echo done
