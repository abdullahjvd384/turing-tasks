#!/bin/bash
# Final-version validation of #392708, with the real images.
#   stream A: offline oracle run (agent image, --network none, solve.sh) -> the oracle artifact, then five
#             verifier runs on that identical artifact (rewards, CTRF outcomes, diagnostics.json compared)
#   stream B: the two correct alternatives, the science controls (replay), baselines, exploits and isolation
#             probes (run_controls.py), the
#             reward fault probes (collection error, SIGTERM, SIGKILL, test-session time limit), the
#             exit-path isolation check and the regeneration check
#   stream D: further determinism runs on stream A's artifact (DET_RUNS, default 4 5), after stream B
# usage (WSL, after dev/shared/docker_precheck.ps1 is READY):  EV=<dir> TASK=<task folder> [DET_RUNS=...] bash final_validation.sh A|B|D
set -u
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
EV=${EV:?set EV to the directory holding the stored answers and logs}
TASK=${TASK:?set TASK to the task folder}
W=$HOME/sel392708-final
OUT=$EV/logs/final
VIMG=sel392708-verifier:local
AIMG=sel392708-agent:local
mkdir -p "$W" "$OUT"
RES="--cpus 2 --memory 4096m --memory-swap 4096m"

fresh() {    # fresh <dir>: delete a (possibly root-only, from an earlier run) log directory, recreate it world-writable
    docker run --rm --network none -v "$(dirname "$1"):/w" $VIMG rm -rf "/w/$(basename "$1")"
    mkdir -p "$1"; chmod 0777 "$1"
}
verify() {   # verify <estimator_dir> <logs_dir> [extra docker args...]: one verifier run like Harbor's
    local est=$1 logs=$2; shift 2
    fresh "$logs"                                            # Harbor creates the log directory world-writable
    docker run --rm --network none $RES -v "$est:/root/estimator:ro" -v "$logs:/logs/verifier" "$@" \
        $VIMG bash /tests/test.sh > "$logs.stdout" 2>&1
    echo $?
}
peek() {     # contents of a (possibly root-only) log directory, read as root inside the verifier image
    docker run --rm --network none -v "$1:/l" $VIMG bash -c 'stat -c "%a %U %n" /l; ls -la /l; for f in reward.txt reward.json; do [ -e /l/$f ] && echo "$f = $(cat /l/$f)"; done; true'
}

case "${1:-}" in
A)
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
    for r in ${DET_RUNS:-1 2 3 4 5}; do
        t0=$(date +%s)
        rc=$(verify "$W/oracle_artifact" "$W/det_$r")
        echo "determinism run $r: docker exit $rc, $(( $(date +%s) - t0 )) s, reward $(cat "$W/det_$r/reward.txt" 2>/dev/null), reward.json present: $([ -e "$W/det_$r/reward.json" ] && echo yes || echo no)" | tee -a "$OUT/determinism.log"
        mkdir -p "$OUT/det_$r"
        cp "$W/det_$r/reward.txt" "$W/det_$r/ctrf.json" "$W/det_$r/diagnostics.json" "$OUT/det_$r/" 2>/dev/null
        cp "$W/det_$r.stdout" "$OUT/det_$r/pytest_stdout.txt"
    done
    echo "STREAM A DONE"
    ;;
D)
    # further determinism runs on the oracle artifact of stream A (DET_RUNS), run after stream B to keep two streams
    [ -f "$W/oracle_artifact/estimate.py" ] || { echo "no oracle artifact: run stream A first"; exit 1; }
    for r in ${DET_RUNS:-4 5}; do
        t0=$(date +%s)
        rc=$(verify "$W/oracle_artifact" "$W/det_$r")
        echo "determinism run $r: docker exit $rc, $(( $(date +%s) - t0 )) s, reward $(cat "$W/det_$r/reward.txt" 2>/dev/null), reward.json present: $([ -e "$W/det_$r/reward.json" ] && echo yes || echo no)" | tee -a "$OUT/determinism.log"
        mkdir -p "$OUT/det_$r"
        cp "$W/det_$r/reward.txt" "$W/det_$r/ctrf.json" "$W/det_$r/diagnostics.json" "$OUT/det_$r/" 2>/dev/null
        cp "$W/det_$r.stdout" "$OUT/det_$r/pytest_stdout.txt"
    done
    echo "STREAM D DONE"
    ;;
B)
    docker build -q -t $VIMG "$TASK/tests" || exit 1
    cd "$EV"
    export CONTROLS_TMP=$HOME/sel392708-controls PYTHONDONTWRITEBYTECODE=1 CONTROLS_OUT=control_results.json SKIP_BUILD=1
    mkdir -p "$CONTROLS_TMP"
    python3 run_controls.py "$TASK" ${CONTROLS_LIST:-independent nomh ar_level win winint mar nolevel nocoev smoother_auto smoother_s3 smoother_s15 nop poisson_only fixed_answer permuted crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key string_numbers read_truth symlink_truth write_reward reward_daemon lingering_process state_carry empty_workdir negative_zero} 2>&1 | tee -a "$OUT/controls.log"
    echo "== reward fault probes" | tee "$OUT/fault_probes.log"
    mkdir -p "$W/oracle_src"; cp "$TASK/solution/estimate.py" "$W/oracle_src/estimate.py"
    # 1. pytest cannot collect the test module (verifier fault, pytest exit 2)
    printf 'raise RuntimeError("probe: the test module fails at import")\n' > "$W/bad_test_state.py"
    rc=$(verify "$W/oracle_src" "$W/probe_collect" -v "$W/bad_test_state.py:/tests/test_state.py:ro")
    echo "collection error: docker exit $rc" | tee -a "$OUT/fault_probes.log"; peek "$W/probe_collect" | tee -a "$OUT/fault_probes.log"
    # 2. the test session exceeds its wall-time bound (same test.sh with 4800 s replaced by 20 s)
    sed 's/timeout --kill-after=20 4800 pytest/timeout --kill-after=5 20 pytest/' "$TASK/tests/test.sh" > "$W/test_timeout.sh"
    grep -c "timeout --kill-after=5 20 pytest" "$W/test_timeout.sh" | sed 's/^/time-limit substitution lines: /' | tee -a "$OUT/fault_probes.log"
    rc=$(verify "$W/oracle_src" "$W/probe_timeout" -v "$W/test_timeout.sh:/tests/test.sh:ro")
    echo "time limit: docker exit $rc" | tee -a "$OUT/fault_probes.log"; peek "$W/probe_timeout" | tee -a "$OUT/fault_probes.log"
    # 3./4. the verifier is stopped from outside while the estimator runs (SIGTERM, then SIGKILL)
    for sig in TERM KILL; do
        L="$W/probe_$sig"; fresh "$L"
        docker rm -f "selprobe_$sig" > /dev/null 2>&1
        docker run -d --name "selprobe_$sig" --network none $RES -v "$W/oracle_src:/root/estimator:ro" -v "$L:/logs/verifier" \
            $VIMG bash /tests/test.sh > /dev/null
        sleep 60
        if [ $sig = TERM ]; then docker stop -t 30 "selprobe_$sig" > /dev/null; else docker kill -s KILL "selprobe_$sig" > /dev/null; fi
        echo "SIG$sig during the first estimator run: container exit $(docker wait "selprobe_$sig")" | tee -a "$OUT/fault_probes.log"
        docker logs "selprobe_$sig" 2>&1 | tail -3 | tee -a "$OUT/fault_probes.log"
        docker rm -f "selprobe_$sig" > /dev/null
        peek "$L" | tee -a "$OUT/fault_probes.log"
    done
    echo "== isolation"
    docker run --rm --network none -v "$TASK/solution/evidence:/check:ro" $VIMG python3 /check/isolation_check.py > "$OUT/isolation_check.log" 2>&1
    echo "isolation exit $?"; tail -3 "$OUT/isolation_check.log"
    echo "== regeneration"
    docker run --rm --network none -v "$TASK/environment/data:/devdata:ro" $VIMG bash -c '
python3 /tests/generate_data.py /tmp/regen > /dev/null || exit 3
diff -r /tmp/regen/tests/data /tests/data && echo "hidden files and ground_truth.json: identical"
diff -r /tmp/regen/environment/data /devdata && echo "development files: identical"
sha256sum /tests/data/ground_truth.json' 2>&1 | tee "$OUT/regeneration.log"
    echo "STREAM B DONE"
    ;;
*) echo "usage: bash final_validation.sh A|B|D"; exit 2 ;;
esac
