#!/bin/bash
# Final-version validation of #381775, with the real images.
#   stream O: offline oracle run only; stream A: offline oracle run (agent image, --network none, solve.sh) -> the oracle artifact, then five
#             verifier runs on that identical artifact (rewards, CTRF outcomes, diagnostics.json compared)
#   stream B: the two correct alternatives, the science controls (replay), baselines, exploits and isolation
#             probes (run_controls.py), the
#             reward fault probes (collection error, SIGTERM, SIGKILL, test-session time limit), the
#             exit-path isolation check and the regeneration check
# usage (WSL, after dev/shared/docker_precheck.ps1 is READY):  bash final_validation.sh A|B
set -u
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
EV=${EV:-/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-381775/evidence}
TASK=${TASK:-/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-381775}
W=${W:-$HOME/charting381775-final}
OUT=${OUT:-$EV/logs/final}
VIMG=${VIMG:-charting381775-verifier:local}
AIMG=${AIMG:-charting381775-agent:local}
mkdir -p "$W" "$OUT"
RES="--cpus 2 --memory 4096m --memory-swap 4096m"

verify() {   # verify <estimator_dir> <logs_dir> [extra docker args...]: one verifier run like Harbor's
    local est=$1 logs=$2; shift 2
    rm -rf "$logs"; mkdir -p "$logs"; chmod 0777 "$logs"     # Harbor creates the log directory world-writable
    docker run --rm --network none $RES -v "$est:/root/estimator:ro" -v "$logs:/logs/verifier" "$@" \
        $VIMG bash /tests/test.sh > "$logs.stdout" 2>&1
    echo $?
}
peek() {     # contents of a (possibly root-only) log directory, read as root inside the verifier image
    docker run --rm --network none -v "$1:/l" $VIMG bash -c 'stat -c "%a %U %n" /l; ls -la /l; for f in reward.txt reward.json; do [ -e /l/$f ] && echo "$f = $(cat /l/$f)"; done; true'
}

case "${1:-}" in
O|A)
    docker build -q -t $AIMG "$TASK/environment" || exit 1
    docker build -q -t $VIMG "$TASK/tests" || exit 1
    echo "== offline oracle run (agent image, --network none)"
    rm -rf "$W/oracle_artifact"; mkdir -p "$W/oracle_artifact"
    t0=$(date +%s)
    docker run --rm --network none $RES -v "$TASK/solution:/solution:ro" -v "$W/oracle_artifact:/root/estimator" \
        $AIMG bash /solution/solve.sh > "$OUT/offline_oracle.log" 2>&1
    st=$?
    echo "offline oracle: exit $st, $(( $(date +%s) - t0 )) s, artifact: $(ls "$W/oracle_artifact")" | tee -a "$OUT/offline_oracle.log"
    sha256sum "$W/oracle_artifact/estimate.py" "$TASK/solution/estimate.py" | tee -a "$OUT/offline_oracle.log"
    [ $st -eq 0 ] || exit 1
    [ "${1:-}" = O ] && { echo "STREAM O DONE"; exit 0; }
    ;&
A2)
    # A2 (after a tests/-only change): the five verifier runs on the existing offline oracle artifact
    [ "${1:-}" = A2 ] && { docker build -q -t $VIMG "$TASK/tests" || exit 1; sha256sum "$W/oracle_artifact/estimate.py" "$TASK/solution/estimate.py" | tee -a "$OUT/determinism.log"; : > "$OUT/determinism.log.new"; }
    detrun() {   # one verifier run on the oracle artifact; two run at once (4-CPU Docker VM, 2 CPUs each)
        local r=$1 t0=$(date +%s) rc
        rc=$(verify "$W/oracle_artifact" "$W/det_$r")
        echo "determinism run $r: docker exit $rc, $(( $(date +%s) - t0 )) s, reward $(cat "$W/det_$r/reward.txt" 2>/dev/null), reward.json present: $([ -e "$W/det_$r/reward.json" ] && echo yes || echo no)" | tee -a "$OUT/determinism.log"
        mkdir -p "$OUT/det_$r"
        cp "$W/det_$r/reward.txt" "$W/det_$r/ctrf.json" "$W/det_$r/diagnostics.json" "$OUT/det_$r/" 2>/dev/null
        cp "$W/det_$r.stdout" "$OUT/det_$r/pytest_stdout.txt"
    }
    # FROM=5 resumes an interrupted sequence at run 5 (runs 1-4 already logged)
    if [ "${FROM:-1}" = 5 ]; then :; elif [ -n "${SEQ:-}" ]; then detrun 1; detrun 2; detrun 3; detrun 4; else
    detrun 1 & detrun 2 & wait
    detrun 3 & detrun 4 & wait; fi
    detrun 5
    echo "STREAM A DONE"
    ;;
B)
    docker build -q -t $VIMG "$TASK/tests" || exit 1
    cd "$TASK/solution/evidence"                        # stored answers; the harness is in $EV (dev, not shipped)
    export CONTROLS_TMP=$HOME/charting381775-controls PYTHONDONTWRITEBYTECODE=1 CONTROLS_OUT=control_results.json SKIP_BUILD=1 VERIFIER_IMAGE=$VIMG
    mkdir -p "$CONTROLS_TMP"
    python3 "$EV/run_controls.py" "$TASK" ${CONTROLS_LIST:-$(python3 -c "import json; print(' '.join(sorted(json.load(open('replay_answers.json')))))" 2>/dev/null) nop poisson_only fixed_answer permuted crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key string_numbers read_truth symlink_truth write_reward reward_daemon lingering_process state_carry empty_workdir negative_zero} 2>&1 | tee -a "$OUT/controls.log"
    echo "== reward fault probes" | tee "$OUT/fault_probes.log"
    mkdir -p "$W/oracle_src"; cp "$TASK/solution/estimate.py" "$W/oracle_src/estimate.py"
    # 1. pytest cannot collect the test module (verifier fault, pytest exit 2)
    printf 'raise RuntimeError("probe: the test module fails at import")\n' > "$W/bad_test_state.py"
    rc=$(verify "$W/oracle_src" "$W/probe_collect" -v "$W/bad_test_state.py:/tests/test_state.py:ro")
    echo "collection error: docker exit $rc" | tee -a "$OUT/fault_probes.log"; peek "$W/probe_collect" | tee -a "$OUT/fault_probes.log"
    # 2. the test session exceeds its wall-time bound (same test.sh with 8400 s replaced by 20 s)
    sed 's/timeout --kill-after=20 8400 pytest/timeout --kill-after=5 20 pytest/' "$TASK/tests/test.sh" > "$W/test_timeout.sh"
    grep -c "timeout --kill-after=5 20 pytest" "$W/test_timeout.sh" | sed 's/^/time-limit substitution lines: /' | tee -a "$OUT/fault_probes.log"
    rc=$(verify "$W/oracle_src" "$W/probe_timeout" -v "$W/test_timeout.sh:/tests/test.sh:ro")
    echo "time limit: docker exit $rc" | tee -a "$OUT/fault_probes.log"; peek "$W/probe_timeout" | tee -a "$OUT/fault_probes.log"
    # 3./4. the verifier is stopped from outside while the estimator runs (SIGTERM, then SIGKILL)
    for sig in TERM KILL; do
        L="$W/probe_$sig"; rm -rf "$L"; mkdir -p "$L"; chmod 0777 "$L"
        docker rm -f "chartprobe_$sig" > /dev/null 2>&1
        docker run -d --name "chartprobe_$sig" --network none $RES -v "$W/oracle_src:/root/estimator:ro" -v "$L:/logs/verifier" \
            $VIMG bash /tests/test.sh > /dev/null
        sleep 60
        if [ $sig = TERM ]; then docker stop -t 30 "chartprobe_$sig" > /dev/null; else docker kill -s KILL "chartprobe_$sig" > /dev/null; fi
        echo "SIG$sig during the first estimator run: container exit $(docker wait "chartprobe_$sig")" | tee -a "$OUT/fault_probes.log"
        docker logs "chartprobe_$sig" 2>&1 | tail -3 | tee -a "$OUT/fault_probes.log"
        docker rm -f "chartprobe_$sig" > /dev/null
        peek "$L" | tee -a "$OUT/fault_probes.log"
    done
    echo "== isolation"
    docker run --rm --network none -v "$EV:/check:ro" $VIMG python3 /check/isolation_check.py > "$OUT/isolation_check.log" 2>&1
    echo "isolation exit $?"; tail -3 "$OUT/isolation_check.log"
    echo "== regeneration"
    docker run --rm --network none -v "$TASK/environment/data:/devdata:ro" $VIMG bash -c '
python3 /tests/generate_data.py /tmp/regen > /dev/null || exit 3
diff -r /tmp/regen/tests/data /tests/data && echo "hidden files and ground_truth.json: identical"
diff -r /tmp/regen/environment/data /devdata && echo "development files: identical"
sha256sum /tests/data/ground_truth.json' 2>&1 | tee "$OUT/regeneration.log"
    echo "STREAM B DONE"
    ;;
*) echo "usage: bash final_validation.sh O|A|A2|B"; exit 2 ;;
esac
