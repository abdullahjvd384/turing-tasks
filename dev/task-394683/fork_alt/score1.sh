#!/bin/bash
# usage: score1.sh <prog> <data_dir> <out.json>
cd "C:/Users/abdul/OneDrive/Desktop/Turing-tasks"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
s=$(date +%s)
.venv/Scripts/python.exe "$1" --data-dir "$2" --output "$3" || { echo FAILED; exit 1; }
e=$(date +%s)
.venv/Scripts/python.exe -c "
import json,numpy as np
o=json.load(open('$3'));t=json.load(open('$2/truth.json'))
A=np.array(o['branching_matrix']);At=np.array(t['branching_matrix'])
rho=max(abs(np.linalg.eigvals(A)))
print('$1', 'sec', $e-$s, 'maxA', round(float(abs(A-At).max()),4), 'drho', round(float(rho-t['spectral_radius']),4), 'maxf', round(float(abs(np.array(o['endogenous_fraction'])-np.array(t['endogenous_fraction'])).max()),4))
print('A', A.round(3).tolist()); print('At', At.round(3).tolist()); print('f', o['endogenous_fraction'], t['endogenous_fraction'])"
