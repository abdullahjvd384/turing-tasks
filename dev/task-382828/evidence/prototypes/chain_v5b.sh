#!/bin/bash
# Remaining calibration jobs of v5b, resumable (finished rows are skipped). Run from Git Bash in the
# repository root:  bash dev/task-382828/evidence/prototypes/chain_v5b.sh
# 1. negative variants on 6 replicates (appends to calibration_runs.jsonl)
# 2. all named variants and the 54 crux-free combinations on the real hidden surveys
# 3. simple models on the development surveys (they must look fine there)
cd "$(dirname "$0")/../../../.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
PY=.venv/Scripts/python.exe
E=dev/task-382828/evidence
L=$E/prototypes/logs
$PY -u $E/calibrate.py $E/calibration_runs.jsonl 0 6 mix_cz_exact,mix_res010,mix_graded,mix_coarse,mix_linear,linear_careless,const_mix,fixed_shape,const_scatter,fixed_cz_exact,typical_careful,observed_quantiles > $L/calib_v5b_neg.log 2>&1; echo "negatives calibration exit $? $(date +%T)"
$PY -u $E/calibrate.py $E/real_hidden_runs.jsonl real real > $L/real5b_named.log 2>&1; echo "real named exit $? $(date +%T)"
$PY -u $E/calibrate.py $E/real_hidden_runs.jsonl real real grid > $L/real5b_grid.log 2>&1; echo "real grid exit $? $(date +%T)"
rm -f $L/real_check_v5_dev.jsonl
$PY -u $E/prototypes/real_check_v5.py dev all reference,mix_alt,mix_graded,mix_linear,fixed_shape $L/real_check_v5_dev.jsonl > $L/real_check_v5_dev.log 2>&1; echo "dev check exit $? $(date +%T)"
