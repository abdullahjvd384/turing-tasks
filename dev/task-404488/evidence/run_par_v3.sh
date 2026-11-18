#!/bin/bash
# v3.0.0 validation of #404488 with 2-CPU lanes (Docker VM at 10 CPUs). Same scripts as run_final.sh, scheduled in
# parallel; the old artifact directories are kept, this run uses a new one.
#   lane A    0,1        offline oracle (oracle_artifact_v3) -> verifier runs run_1 run_3 run_5
#   lane ALT  4,5 6,7    alt_a and alt_b live (parallel) -> runs run_2 run_4 on 4,5; then stream P on 6,7
#   lane C    8,9 2,3    every other control (two parallel streams)
set -u
export MSYS_NO_PATHCONV=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
HERE=$(cd "$(dirname "$0")" && pwd -W)
ROOT=$(cd "$(dirname "$0")/../../.." && pwd -W)
TASK=$ROOT/tasks/task-404488
EVS=$TASK/solution/evidence
OUT=$HERE/logs/final_v3
ART=$HERE/oracle_artifact_v3
PY=$ROOT/.venv/Scripts/python.exe
export VERIFIER_IMAGE=404488-verifier:local AGENT_IMAGE=404488-agent:local
mkdir -p "$OUT"
[ -e "$ART" ] && { echo "$ART exists: choose a new artifact directory"; exit 2; }
docker info > /dev/null 2>&1 || { echo "Docker is not up"; exit 2; }
docker build -q -t $AGENT_IMAGE "$TASK/environment" && docker build -q -t $VERIFIER_IMAGE "$TASK/tests" || { echo "BUILD FAILED"; exit 1; }
echo "images built $(date): agent $(docker image inspect -f '{{.Id}}' $AGENT_IMAGE | cut -c1-19), verifier $(docker image inspect -f '{{.Id}}' $VERIFIER_IMAGE | cut -c1-19)"
for f in determinism alternatives_results.json control_results.json fault_probes.txt offline_oracle.txt final_validation.txt; do
    [ -e "$EVS/$f" ] && { echo "$EVS/$f exists: move it aside first"; exit 2; }
done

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
    CPUSETS="4,5;6,7" SKIP_BUILD=1 CONTROLS_OUT=alternatives_results.json CONTROLS_LOGS="$OUT/controls" \
        "$PY" run_controls.py "$TASK" alt_a alt_b
    echo "== stream P on 6,7 (background) $(date)"
    (CPUSET=6,7 ISO_CPUSET=6,7,3 "$PY" "$EVS/probes.py" "$TASK" "$EVS/fault_probes.txt" faults readonly regen isolation \
        > "$OUT/streamP.log" 2>&1; echo "STREAM P DONE $(date)" >> "$OUT/streamP.log") &
    until [ -e "$OUT/oracle.done" ]; do sleep 15; done
    echo "== runs 2 4 $(date)"
    CPUSET=4,5 "$PY" "$EVS/verifier_runs.py" "$TASK" "$ART" "$EVS/determinism" run_2 run_4
    wait
    echo "LANE ALT DONE $(date)"
}
laneC() {
    cd "$EVS" || return 1
    local list
    list=$("$PY" -c "import sys; sys.argv = ['x', r'$TASK']; import run_controls as R; print(' '.join(n for n in R.EXPECT if n not in R.LIVE_ALTERNATIVES and n != 'oracle'))")
    echo "== controls $(date): $list"
    CPUSETS="8,9;2,3" SKIP_BUILD=1 CONTROLS_OUT=control_results.json CONTROLS_LOGS="$OUT/controls" \
        "$PY" run_controls.py "$TASK" $list
    echo "LANE C DONE $(date)"
}
rm -f "$OUT/oracle.done"
laneA > "$OUT/laneA.log" 2>&1 &
laneALT > "$OUT/laneALT.log" 2>&1 &
laneC > "$OUT/laneC.log" 2>&1 &
wait
tail -n 3 "$OUT/laneA.log" "$OUT/laneALT.log" "$OUT/laneC.log" "$OUT/streamP.log"
(cd "$EVS" && "$PY" compare_runs.py "$TASK")
echo "ALL LANES DONE $(date)"
