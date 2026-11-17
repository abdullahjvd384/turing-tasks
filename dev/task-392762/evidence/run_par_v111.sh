#!/bin/bash
# v1.1.1 re-validation of #392762 with five 2-CPU lanes (Docker VM at 10 CPUs). Same scripts as run_final.sh, only
# scheduled in parallel (stream P already passed on the v1.1.1 tests: logs/final/streamP.log, fault_probes.txt).
#   lane 0,1      offline oracle (new artifact dir) -> verifier runs run_1 run_3 run_5
#   lanes 4,5 6,7 alt_ar and alt_mmpp live (parallel)  -> then run_2 run_4 on 4,5
#   lanes 8,9 2,3 every other control (two parallel streams)
set -u
export MSYS_NO_PATHCONV=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
HERE=$(cd "$(dirname "$0")" && pwd -W)
ROOT=$(cd "$(dirname "$0")/../../.." && pwd -W)
TASK=$ROOT/tasks/task-392762
EVS=$TASK/solution/evidence
OUT=$HERE/logs/final
ART=$HERE/oracle_artifact_v111
PY=$ROOT/.venv/Scripts/python.exe
export VERIFIER_IMAGE=anticip392762-verifier:local AGENT_IMAGE=anticip392762-agent:local
mkdir -p "$OUT"
docker info > /dev/null 2>&1 || { echo "Docker is not up"; exit 2; }
docker build -q -t $AGENT_IMAGE "$TASK/environment" && docker build -q -t $VERIFIER_IMAGE "$TASK/tests" || { echo "BUILD FAILED"; exit 1; }
echo "images built $(date): agent $(docker image inspect -f '{{.Id}}' $AGENT_IMAGE | cut -c1-19), verifier $(docker image inspect -f '{{.Id}}' $VERIFIER_IMAGE | cut -c1-19)"
rm -rf "$EVS/determinism"; rm -f "$EVS/alternatives_results.json" "$EVS/control_results.json"

laneA() {
    echo "== offline oracle $(date)"
    CPUSET=0,1 "$PY" "$EVS/offline_oracle.py" "$TASK" "$ART" "$EVS/offline_oracle.txt" || { echo "OFFLINE ORACLE FAILED"; return 1; }
    touch "$OUT/oracle.done"
    echo "== runs 1 3 5 $(date)"
    CPUSET=0,1 "$PY" "$EVS/verifier_runs.py" "$TASK" "$ART" "$EVS/determinism" run_1 run_3 run_5
    echo "LANE A DONE $(date)"
}
laneALT() {
    cd "$EVS" || return 1
    echo "== alternatives live $(date)"
    CPUSETS="4,5;6,7" SKIP_BUILD=1 CONTROLS_OUT=alternatives_results.json "$PY" run_controls.py "$TASK" alt_ar alt_mmpp
    until [ -e "$OUT/oracle.done" ]; do sleep 15; done
    echo "== runs 2 4 $(date)"
    CPUSET=4,5 "$PY" "$EVS/verifier_runs.py" "$TASK" "$ART" "$EVS/determinism" run_2 run_4
    echo "LANE ALT DONE $(date)"
}
laneC() {
    cd "$EVS" || return 1
    local list
    list=$("$PY" -c "import sys; sys.argv = ['x', r'$TASK']; import run_controls as R; print(' '.join(n for n in R.EXPECT if n not in R.LIVE_ALTERNATIVES and n != 'oracle'))")
    echo "== controls $(date): $list"
    CPUSETS="8,9;2,3" SKIP_BUILD=1 CONTROLS_OUT=control_results.json "$PY" run_controls.py "$TASK" $list
    echo "LANE C DONE $(date)"
}
rm -f "$OUT/oracle.done"
laneA > "$OUT/laneA.log" 2>&1 &
laneALT > "$OUT/laneALT.log" 2>&1 &
laneC > "$OUT/laneC.log" 2>&1 &
wait
tail -n 3 "$OUT/laneA.log" "$OUT/laneALT.log" "$OUT/laneC.log"
(cd "$EVS" && "$PY" compare_runs.py "$TASK")
echo "ALL LANES DONE $(date)"
