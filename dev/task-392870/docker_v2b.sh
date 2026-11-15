#!/bin/bash
# Re-run, on the final solution/estimate.py, everything that depends on it: offline oracle, five verifier runs, the
# live oracle and both live alternatives (single run_controls writer); then probes and the comparison.
set -u
cd "$(dirname "$0")/../.."
export MSYS_NO_PATHCONV=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
PY=.venv/Scripts/python.exe
TASK=tasks/task-392870
EV=$TASK/solution/evidence
L=dev/task-392870/docker_logs
stamp() { echo "$(date +%H:%M:%S) $*" | tee -a $L/driver.log; }

until grep -q "controls done" $L/driver.log; do sleep 20; done
stamp "B: final estimate.py $(sha256sum $TASK/solution/estimate.py | cut -c1-12)"
mkdir -p dev/task-392870/superseded/v2_pre_kappa_init
[ -d $EV/determinism ] && mv $EV/determinism dev/task-392870/superseded/v2_pre_kappa_init/determinism
[ -d dev/task-392870/oracle_artifact ] && mv dev/task-392870/oracle_artifact dev/task-392870/superseded/v2_pre_kappa_init/oracle_artifact
cp $EV/offline_oracle.txt dev/task-392870/superseded/v2_pre_kappa_init/ 2>/dev/null

stamp "B1: offline oracle + runs 1-2 (0,1) || live oracle, alt_ar, alt_mmpp (2,3;4,5)"
( CPUSET=0,1 $PY $EV/offline_oracle.py $TASK dev/task-392870/oracle_artifact $EV/offline_oracle.txt > $L/offline_oracle_b.log 2>&1; stamp "offline oracle done rc=$?"
  CPUSET=0,1 $PY $EV/verifier_runs.py $TASK dev/task-392870/oracle_artifact $EV/determinism run_1 run_2 > $L/vr_b12.log 2>&1; stamp "runs 1-2 done rc=$?" ) &
( SKIP_BUILD=1 CPUSETS="2,3;4,5" $PY $EV/run_controls.py $TASK oracle alt_ar alt_mmpp > $L/controls_live_b.log 2>&1; stamp "live oracle + alternatives done rc=$?" ) &
wait
stamp "B2: runs 3-5"
( CPUSET=0,1 $PY $EV/verifier_runs.py $TASK dev/task-392870/oracle_artifact $EV/determinism run_3 > $L/vr_b3.log 2>&1; stamp "run 3 done rc=$?" ) &
( CPUSET=2,3 $PY $EV/verifier_runs.py $TASK dev/task-392870/oracle_artifact $EV/determinism run_4 > $L/vr_b4.log 2>&1; stamp "run 4 done rc=$?" ) &
( CPUSET=4,5 $PY $EV/verifier_runs.py $TASK dev/task-392870/oracle_artifact $EV/determinism run_5 > $L/vr_b5.log 2>&1; stamp "run 5 done rc=$?" ) &
wait
stamp "B3: probes"
CPUSET=0,1 ISO_CPUSET=2-5 $PY $EV/probes.py $TASK $EV/fault_probes.txt faults readonly regen isolation > $L/probes.log 2>&1; stamp "probes done rc=$?"
$PY $EV/compare_runs.py $TASK > $L/compare.log 2>&1; stamp "compare done rc=$?"
stamp "ALL DONE"
