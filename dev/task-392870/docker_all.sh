#!/bin/bash
# Docker validation of #392870 in three 2-CPU streams (Docker VM: 6 CPUs). Logs in dev/task-392870/docker_logs/.
set -u
cd "$(dirname "$0")/../.."
export MSYS_NO_PATHCONV=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
PY=.venv/Scripts/python.exe
TASK=tasks/task-392870
EV=$TASK/solution/evidence
L=dev/task-392870/docker_logs
mkdir -p $L
stamp() { echo "$(date +%H:%M:%S) $*" | tee -a $L/driver.log; }

stamp "build images (--no-cache --pull)"
docker build --no-cache --pull -t news392870-agent:local $TASK/environment > $L/build_agent.log 2>&1 &
docker build --no-cache --pull -t news392870-verifier:local $TASK/tests > $L/build_verifier.log 2>&1 &
wait
docker image inspect news392870-agent:local --format '{{.Id}}' | tee -a $L/driver.log
docker image inspect news392870-verifier:local --format '{{.Id}}' | tee -a $L/driver.log

stamp "phase 1: offline oracle (0,1) || controls (2,3;4,5)"
rm -rf dev/task-392870/oracle_artifact
( CPUSET=0,1 $PY $EV/offline_oracle.py $TASK dev/task-392870/oracle_artifact $EV/offline_oracle.txt > $L/offline_oracle.log 2>&1; stamp "offline oracle done rc=$?" ) &
( SKIP_BUILD=1 CPUSETS="2,3;4,5" $PY $EV/run_controls.py $TASK > $L/controls.log 2>&1; stamp "controls done rc=$?" ) &
wait

stamp "phase 2: five verifier runs + two live alternatives over three streams"
( CPUSET=0,1 $PY $EV/verifier_runs.py $TASK dev/task-392870/oracle_artifact $EV/determinism run_1 run_2 > $L/vr_a.log 2>&1; stamp "runs 1-2 done rc=$?" ) &
( CPUSET=2,3 $PY $EV/verifier_runs.py $TASK dev/task-392870/oracle_artifact $EV/determinism run_3 run_4 > $L/vr_b.log 2>&1; stamp "runs 3-4 done rc=$?" ) &
( CPUSET=4,5 $PY $EV/verifier_runs.py $TASK dev/task-392870/oracle_artifact $EV/determinism run_5 > $L/vr_c.log 2>&1; stamp "run 5 done rc=$?"
  CONTROLS_OUT=alternatives_results.json SKIP_BUILD=1 CPUSETS="4,5" $PY $EV/run_controls.py $TASK alt_mmpp > $L/alt_mmpp.log 2>&1; stamp "alt_mmpp done rc=$?" ) &
wait
( CONTROLS_OUT=alternatives_results.json SKIP_BUILD=1 CPUSETS="0,1" $PY $EV/run_controls.py $TASK alt_ar > $L/alt_ar.log 2>&1; stamp "alt_ar done rc=$?" ) &
( CPUSET=2,3 ISO_CPUSET=2-5 $PY $EV/probes.py $TASK $EV/fault_probes.txt faults readonly regen isolation > $L/probes.log 2>&1; stamp "probes done rc=$?" ) &
wait
stamp "compare runs"
$PY $EV/compare_runs.py $TASK > $L/compare.log 2>&1; stamp "compare done rc=$?"
stamp "ALL DONE"
