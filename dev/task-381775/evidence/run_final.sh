#!/bin/bash
# Final validation of #381775 v1.1.0 in five pinned 2-CPU lanes (Docker VM at 10 CPUs), all with the real images:
#   lane A    0,1        offline oracle (agent image, --network none, solve.sh) -> verifier runs run_1 run_3 run_5
#   lane ALT  4,5 / 6,7  the two correct alternatives LIVE (independent, fine_variant) -> runs run_2 run_4 on 4,5
#   lane C    8,9 / 2,3  every other control (two parallel streams) -> stream P on 8,9: reward fault probes,
#                        read-only probe, regeneration in the verifier image, exit-path isolation check
# Outputs stay here (dev/task-381775/evidence, not uploaded); copy_evidence.sh copies the shipped subset.
set -u
export MSYS_NO_PATHCONV=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
HERE=$(cd "$(dirname "$0")" && pwd -W)
ROOT=$(cd "$(dirname "$0")/../../.." && pwd -W)
TASK=$ROOT/tasks/task-381775
OUT=$HERE/logs/final
ART=$HERE/oracle_artifact_v110
PY=$ROOT/.venv/Scripts/python.exe
export VERIFIER_IMAGE=remed381775-verifier:local AGENT_IMAGE=remed381775-agent:local
mkdir -p "$OUT"
docker info > /dev/null 2>&1 || { echo "Docker is not up"; exit 2; }
docker build -q -t $AGENT_IMAGE "$TASK/environment" && docker build -q -t $VERIFIER_IMAGE "$TASK/tests" || { echo "BUILD FAILED"; exit 1; }
echo "images built $(date): agent $(docker image inspect -f '{{.Id}}' $AGENT_IMAGE | cut -c1-19), verifier $(docker image inspect -f '{{.Id}}' $VERIFIER_IMAGE | cut -c1-19)"
for f in alternatives_results.json control_results.json offline_oracle.txt probes.txt; do
    [ -e "$HERE/$f" ] && { echo "refusing: $HERE/$f exists (move it aside first)"; exit 3; }
done
[ -e "$HERE/determinism" ] && { echo "refusing: $HERE/determinism exists (move it aside first)"; exit 3; }

laneA() {
    echo "== offline oracle $(date)"
    CPUSET=0,1 "$PY" "$HERE/offline_oracle.py" "$TASK" "$ART" "$HERE/offline_oracle.txt" || { echo "OFFLINE ORACLE FAILED"; return 1; }
    touch "$OUT/oracle.done"
    echo "== runs 1 3 5 $(date)"
    CPUSET=0,1 "$PY" "$HERE/verifier_runs.py" "$TASK" "$ART" "$HERE/determinism" run_1 run_3 run_5
    echo "LANE A DONE $(date)"
}
laneALT() {
    cd "$HERE" || return 1
    echo "== alternatives live $(date)"
    CPUSETS="4,5;6,7" SKIP_BUILD=1 CONTROLS_OUT=alternatives_results.json "$PY" run_controls.py "$TASK" independent fine_variant
    until [ -e "$OUT/oracle.done" ]; do sleep 15; done
    echo "== runs 2 4 $(date)"
    CPUSET=4,5 "$PY" "$HERE/verifier_runs.py" "$TASK" "$ART" "$HERE/determinism" run_2 run_4
    echo "LANE ALT DONE $(date)"
}
laneC() {
    cd "$HERE" || return 1
    local list
    list=$("$PY" -c "import sys; sys.argv = ['x', r'$TASK']; import run_controls as R; print(' '.join(n for n in R.EXPECT if n not in R.LIVE_ALTERNATIVES and n != 'oracle'))")
    echo "== controls $(date): $list"
    CPUSETS="8,9;2,3" SKIP_BUILD=1 CONTROLS_OUT=control_results.json "$PY" run_controls.py "$TASK" $list
    echo "== stream P $(date)"
    CPUSET=8,9 "$PY" "$HERE/probes.py" "$TASK" "$HERE/probes.txt"
    echo "LANE C DONE $(date)"
}
rm -f "$OUT/oracle.done"
laneA > "$OUT/laneA.log" 2>&1 &
laneALT > "$OUT/laneALT.log" 2>&1 &
laneC > "$OUT/laneC.log" 2>&1 &
wait
tail -n 3 "$OUT/laneA.log" "$OUT/laneALT.log" "$OUT/laneC.log"
(cd "$HERE" && "$PY" compare_runs.py "$TASK")
echo "ALL LANES DONE $(date)"
