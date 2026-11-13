#!/bin/bash
# v1.0.1 validation of #404404 (signed-flow-reflexivity) on this laptop: native Docker Desktop, Git Bash, no WSL, no
# bind mounts (files go in and out with docker cp: solution/evidence/run_controls.py, offline_oracle.py,
# verifier_runs.py, probes.py, ported from #390027 v1.0.1). v1.0.1 changes tests/ (exact CPU-limit enforcement,
# dev/shared/cpu_watchdog_fix.py) and instruction.md (Writing check 1); estimate.py, data and truth are unchanged.
#
#   A  offline oracle run (agent image, --network none, solve.sh) -> oracle artifact; five verifier runs on it
#   B  the two correct alternatives LIVE, then every other control (replayed science controls, baselines, exploits,
#      contract and isolation probes)
#   P  reward fault probes, read-only probe, in-image regeneration, exit-path isolation check
#
# usage: bash dev/task-404404/evidence/run_v101.sh [build|A|B|P|AB]
# env: CPUSET_A (default 0-1) CPUSETS_B (default 2-3) CPUSET_P (default 4-5) ISO_CPUSET (default 0-5)
set -u
export MSYS_NO_PATHCONV=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
HERE=$(cd "$(dirname "$0")" && pwd -W)
ROOT=$(cd "$(dirname "$0")/../../.." && pwd -W)
TASK=$ROOT/tasks/task-404404
EVS=$TASK/solution/evidence
OUT=$HERE/logs/v101
ART=$HERE/oracle_artifact
PY=${PY:-$ROOT/.venv/Scripts/python.exe}
AIMG=signed404404-agent:local
VIMG=signed404404-verifier:local
export VERIFIER_IMAGE=$VIMG AGENT_IMAGE=$AIMG
CPUSET_A=${CPUSET_A:-0-1}; CPUSETS_B=${CPUSETS_B:-2-3}; CPUSET_P=${CPUSET_P:-4-5}; ISO_CPUSET=${ISO_CPUSET:-0-5}
mkdir -p "$OUT"

build() {
    docker build -q -t $AIMG "$TASK/environment" && docker build -q -t $VIMG "$TASK/tests" || { echo "BUILD FAILED"; exit 1; }
    echo "images built $(date): agent $(docker image inspect -f '{{.Id}}' $AIMG | cut -c1-19), verifier $(docker image inspect -f '{{.Id}}' $VIMG | cut -c1-19)"
}

streamA() {
    echo "== stream A: offline oracle run $(date)"
    CPUSET=$CPUSET_A "$PY" "$EVS/offline_oracle.py" "$TASK" "$ART" "$EVS/offline_oracle.txt" || { echo "OFFLINE ORACLE FAILED"; return 1; }
    echo "== stream A: five verifier runs on the oracle artifact $(date)"
    rm -rf "$OUT/determinism"
    CPUSET=$CPUSET_A "$PY" "$EVS/verifier_runs.py" "$TASK" "$ART" "$OUT/determinism" run_1 run_2 run_3 run_4 run_5 \
        --summary "$EVS/verifier_runs.txt"
    echo "STREAM A DONE $(date)"
}

streamB() {
    cd "$EVS" || return 1
    echo "== stream B: correct alternatives, live $(date)"
    rm -f control_results.json
    CPUSETS=$CPUSETS_B "$PY" run_controls.py "$TASK" alt_mmpp alt_ar --logs "$OUT/controls"
    echo "== stream B: controls $(date)"
    local list
    list=$("$PY" -c "import sys; sys.argv = ['x', r'$TASK']; import run_controls as R; print(' '.join(n for n in R.EXPECT if n not in R.LIVE_ALTERNATIVES and n != 'oracle'))")
    CPUSETS=$CPUSETS_B "$PY" run_controls.py "$TASK" $list --logs "$OUT/controls"
    echo "STREAM B DONE $(date)"
}

streamP() {
    echo "== stream P: fault probes, read-only probe, regeneration, isolation $(date)"
    CPUSET=$CPUSET_P ISO_CPUSET=$ISO_CPUSET "$PY" "$EVS/probes.py" "$TASK" "$EVS/fault_probes.txt" faults readonly regen isolation
    echo "STREAM P DONE $(date)"
}

case "${1:-AB}" in
build) build ;;
A) streamA 2>&1 | tee "$OUT/streamA.log" ;;
B) streamB 2>&1 | tee "$OUT/streamB.log" ;;
P) streamP 2>&1 | tee "$OUT/streamP.log" ;;
AB)
    build
    streamA > "$OUT/streamA.log" 2>&1 &
    sleep 20
    streamB > "$OUT/streamB.log" 2>&1 &
    wait
    tail -3 "$OUT/streamA.log" "$OUT/streamB.log"
    echo "ALL STREAMS DONE $(date)"
    ;;
*) echo "usage: bash run_v101.sh [build|A|B|P|AB]"; exit 2 ;;
esac
