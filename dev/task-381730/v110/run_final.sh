#!/bin/bash
# Final-version validation of #381730 (hawkes-branching-inference; platform slot #380007) with the real images, native Docker Desktop on
# Windows (Git Bash; no WSL, no bind mounts: every file goes in and out with docker cp, see
# tasks/task-381730/solution/evidence/run_controls.py).
#
#   stream A  offline oracle run (agent image, --network none, solve.sh) -> the oracle artifact; then the five verifier
#             runs on that identical artifact (rewards, CTRF outcomes and diagnostics.json compared by compare_runs.py).
#             Runs 1, 3, 5 on CPUSET_A; runs 2, 4 in parallel on CPUSET_A2 if it is set (else all on CPUSET_A).
#   stream B  the two correct alternatives RUN LIVE in the verifier (alt_hmm_coarse, alt_lgcp_ar1 -> alternatives_results.json),
#             then every other control (replayed negative science controls, baselines, exploits, contract and
#             isolation probes -> control_results.json), on the CPU sets CPUSETS_B (';'-separated: parallel streams)
#   stream P  reward fault probes (collection error, session bound, SIGTERM, SIGKILL), the read-only probe, the
#             regeneration check inside the verifier image and the exit-path isolation check -> fault_probes.txt
#   build     docker build of both images (381730-agent:local, 381730-verifier:local)
#   summary   compare_runs.py -> final_validation.txt
#   all       build, then A, B and P in parallel, then summary (default)
#
# usage (Git Bash, from anywhere; Docker Desktop up: `docker info`):
#   bash dev/task-381730/v110/run_final.sh [all|build|A|B|P|summary]
# env: CPUSET_A (default 0,1)  CPUSET_A2 (default empty)  CPUSETS_B (default 2,3)  CPUSET_P (default 4,5)
#      CONTROLS_LIST (stream B controls; default every control but the alternatives)  PY (host Python with numpy)
# The Docker VM has 6 CPUs and about 3.8 GB: three streams at once is the maximum; each verifier container may use up
# to 4 GB, so watch `docker stats` and free RAM, and run fewer streams (e.g. A then B) if the laptop swaps.
set -u
export MSYS_NO_PATHCONV=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
HERE=$(cd "$(dirname "$0")" && pwd -W)
ROOT=$(cd "$(dirname "$0")/../../.." && pwd -W)
TASK=$ROOT/tasks/task-381730
EVS=$TASK/solution/evidence                # shipped evidence (README cites it)
OUT=$HERE/logs/final                        # raw stream logs (not shipped)
ART=$HERE/oracle_artifact                   # the offline oracle artifact (not shipped)
PY=${PY:-$ROOT/.venv/Scripts/python.exe}
AIMG=381730-agent:local
VIMG=381730-verifier:local
export VERIFIER_IMAGE=$VIMG AGENT_IMAGE=$AIMG
CPUSET_A=${CPUSET_A:-0,1}; CPUSET_A2=${CPUSET_A2:-}; CPUSETS_B=${CPUSETS_B:-2,3}; CPUSET_P=${CPUSET_P:-4,5}
mkdir -p "$OUT"

precheck() {
    if grep -q "PLACEHOLDER" "$TASK/tests/test_state.py" "$TASK/instruction.md"; then
        echo "tests/test_state.py or instruction.md still has a PLACEHOLDER: fill the tolerances (calibrate_table.py) first"; exit 2
    fi
    [ -s "$TASK/solution/solve.sh" ] || { echo "missing $TASK/solution/solve.sh"; exit 2; }
    for f in replay_answers.json oracle_answers.json fixed_answer.json; do
        [ -s "$EVS/$f" ] || { echo "missing $EVS/$f: run collect_answers.py first"; exit 2; }
    done
    docker info > /dev/null 2>&1 || { echo "Docker is not up (docker info failed)"; exit 2; }
}

build() {
    docker build -q -t $AIMG "$TASK/environment" && docker build -q -t $VIMG "$TASK/tests" || { echo "BUILD FAILED"; exit 1; }
    echo "images built $(date): agent $(docker image inspect -f '{{.Id}}' $AIMG | cut -c1-19), verifier $(docker image inspect -f '{{.Id}}' $VIMG | cut -c1-19)"
}

streamA() {
    echo "== stream A: offline oracle run $(date)"
    CPUSET=$CPUSET_A "$PY" "$EVS/offline_oracle.py" "$TASK" "$ART" "$EVS/offline_oracle.txt" || { echo "OFFLINE ORACLE FAILED"; return 1; }
    echo "== stream A: five verifier runs on the oracle artifact $(date)"
    rm -rf "$EVS/determinism"
    if [ -n "$CPUSET_A2" ]; then
        CPUSET=$CPUSET_A2 "$PY" "$EVS/verifier_runs.py" "$TASK" "$ART" "$EVS/determinism" run_2 run_4 > "$OUT/streamA2.log" 2>&1 &
        CPUSET=$CPUSET_A "$PY" "$EVS/verifier_runs.py" "$TASK" "$ART" "$EVS/determinism" run_1 run_3 run_5
        wait; cat "$OUT/streamA2.log"
    else
        CPUSET=$CPUSET_A "$PY" "$EVS/verifier_runs.py" "$TASK" "$ART" "$EVS/determinism" run_1 run_2 run_3 run_4 run_5
    fi
    echo "STREAM A DONE $(date)"
}

streamB() {
    cd "$EVS" || return 1
    echo "== stream B: correct alternatives, live $(date)"
    rm -f alternatives_results.json
    CPUSETS=$CPUSETS_B SKIP_BUILD=1 CONTROLS_OUT=alternatives_results.json "$PY" run_controls.py "$TASK" alt_hmm_coarse alt_lgcp_ar1
    echo "== stream B: controls $(date)"
    rm -f control_results.json
    local list=${CONTROLS_LIST:-$("$PY" -c "import sys; sys.argv = ['x', r'$TASK']; import run_controls as R; print(' '.join(n for n in R.EXPECT if n not in R.LIVE_ALTERNATIVES and n != 'oracle'))")}
    CPUSETS=$CPUSETS_B SKIP_BUILD=1 CONTROLS_OUT=control_results.json "$PY" run_controls.py "$TASK" $list
    echo "STREAM B DONE $(date)"
}

streamP() {
    echo "== stream P: fault probes, read-only probe, regeneration, isolation $(date)"
    CPUSET=$CPUSET_P "$PY" "$EVS/probes.py" "$TASK" "$EVS/fault_probes.txt" faults readonly regen isolation
    echo "STREAM P DONE $(date)"
}

summary() {
    (cd "$EVS" && "$PY" compare_runs.py "$TASK")
}

case "${1:-all}" in
build) build ;;
A) precheck; streamA 2>&1 | tee "$OUT/streamA.log" ;;
B) precheck; streamB 2>&1 | tee "$OUT/streamB.log" ;;
P) precheck; streamP 2>&1 | tee "$OUT/streamP.log" ;;
summary) summary ;;
all)
    precheck; build
    streamA > "$OUT/streamA.log" 2>&1 &
    sleep 20
    streamB > "$OUT/streamB.log" 2>&1 &
    sleep 20
    streamP > "$OUT/streamP.log" 2>&1 &
    wait
    tail -2 "$OUT/streamA.log" "$OUT/streamB.log" "$OUT/streamP.log"
    summary
    echo "ALL STREAMS DONE $(date)"
    ;;
*) echo "usage: bash run_final.sh [all|build|A|B|P|summary]"; exit 2 ;;
esac
