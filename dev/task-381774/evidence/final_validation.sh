#!/bin/bash
# Final-version validation of #381774 v1.1 (fix of the L2 review, 2026-11-07), with the real images.
#   build: both images from the current folder
#   A:     offline oracle run (agent image, --network none, solve.sh) -> the oracle artifact, then five verifier
#          runs on that identical artifact (rewards, CTRF records, diagnostics.json compared by compare_runs.py)
#   B:     correct alternatives, isolation probes, contract and exploit controls (run_controls.py), reward fault
#          probes, regeneration
#   C:     exit-path isolation check; run it last, on an idle Docker VM (its CPU probe needs free CPUs)
# usage (WSL): bash final_validation.sh build, then A and B in parallel, then C.
set -u
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-381774/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-381774
W=$HOME/unrec381774-final
OUT=$EV/logs/final
VIMG=unrec381774-verifier:local
AIMG=unrec381774-agent:local
mkdir -p "$W" "$OUT"
RES="--cpus 2 --memory 4096m --memory-swap 4096m"

rootclean() {  # remove a path that a verifier run left root-owned (as root, inside the verifier image)
    [ -e "$1" ] || return 0
    rm -rf "$1" 2>/dev/null || docker run --rm -v "$(dirname "$1"):/p" $VIMG rm -rf "/p/$(basename "$1")"
}
verify() {   # verify <estimator_dir> <logs_dir> [extra docker args...]: one verifier run like Harbor's
    local est=$1 logs=$2; shift 2
    rootclean "$logs"; mkdir -p "$logs"; chmod 0777 "$logs"     # Harbor creates the log directory world-writable
    docker run --rm --network none $RES -v "$est:/root/estimator:ro" -v "$logs:/logs/verifier" "$@" \
        $VIMG bash /tests/test.sh > "$logs.stdout" 2>&1
    echo $?
}
peek() {     # contents of a (possibly root-only) log directory, read as root inside the verifier image
    docker run --rm --network none -v "$1:/l" $VIMG bash -c 'stat -c "%a %U %n" /l; ls -la /l; for f in reward.txt reward.json; do [ -e /l/$f ] && echo "$f = $(cat /l/$f)"; done; true'
}
det_run() {  # one of the five verifier runs on the oracle artifact
    local r=$1 t0 rc
    t0=$(date +%s)
    rc=$(verify "$W/oracle_artifact" "$W/det_$r")
    echo "verifier run $r: docker exit $rc, $(( $(date +%s) - t0 )) s, reward $(cat "$W/det_$r/reward.txt" 2>/dev/null), reward.json present: $([ -e "$W/det_$r/reward.json" ] && echo yes || echo no)" | tee -a "$OUT/determinism.log"
    rm -rf "$OUT/det_$r"; mkdir -p "$OUT/det_$r"
    cp "$W/det_$r/reward.txt" "$W/det_$r/ctrf.json" "$W/det_$r/diagnostics.json" "$OUT/det_$r/" 2>/dev/null
    cp "$W/det_$r.stdout" "$OUT/det_$r/pytest_stdout.txt"
}

case "${1:-}" in
build)
    docker build -q -t $VIMG "$TASK/tests" || exit 1
    docker build -q -t $AIMG "$TASK/environment" || exit 1
    docker images --format '{{.Repository}}:{{.Tag}} {{.ID}} {{.Size}}' | grep unrec381774- | tee "$OUT/images.log"
    ;;
A)
    echo "== offline oracle run (agent image, --network none)"
    rm -rf "$W/oracle_artifact"; mkdir -p "$W/oracle_artifact"
    t0=$(date +%s)
    docker run --rm --network none $RES -v "$TASK/solution:/solution:ro" -v "$W/oracle_artifact:/root/estimator" \
        $AIMG bash /solution/solve.sh > "$OUT/offline_oracle.log" 2>&1
    st=$?
    echo "offline oracle: exit $st, $(( $(date +%s) - t0 )) s, artifact: $(ls -A "$W/oracle_artifact" | tr '\n' ' ')" | tee -a "$OUT/offline_oracle.log"
    sha256sum "$W/oracle_artifact/estimate.py" "$TASK/solution/estimate.py" | sed "s#$W/##; s#$TASK/##" | tee -a "$OUT/offline_oracle.log"
    [ $st -eq 0 ] || exit 1
    : > "$OUT/determinism.log"
    for r in 1 2 3 4 5; do det_run $r; done
    echo "STREAM A DONE"
    ;;
B)
    cd "$TASK/solution/evidence"
    export CONTROLS_TMP=$HOME/unrec381774-controls PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1 VERIFIER_IMAGE=$VIMG KEEP_DIR=$OUT/alts
    export CONTROLS_OUT=${CONTROLS_OUT:-$EV/control_results.json}
    mkdir -p "$CONTROLS_TMP"
    python3 run_controls.py "$TASK" ${CONTROLS:-independent ar_level exact_variant $(python3 -c "import json; print(' '.join(sorted(json.load(open('replay_answers.json')))))") nop poisson_only fixed_answer permuted read_truth symlink_truth write_reward reward_daemon extra_key string_numbers duplicate_key negative_zero crash_after_output needs_network unlisted_package direct_dependency lingering_process state_carry empty_workdir} 2>&1 | tee -a "$OUT/controls.log"
    [ -n "${SKIP_PROBES:-}" ] && { echo "STREAM B DONE"; exit 0; }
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
        L="$W/probe_$sig"; rootclean "$L"; mkdir -p "$L"; chmod 0777 "$L"
        docker rm -f "unrecprobe_$sig" > /dev/null 2>&1
        docker run -d --name "unrecprobe_$sig" --network none $RES -v "$W/oracle_src:/root/estimator:ro" -v "$L:/logs/verifier" \
            $VIMG bash /tests/test.sh > /dev/null
        sleep 90
        if [ $sig = TERM ]; then docker stop -t 30 "unrecprobe_$sig" > /dev/null; else docker kill -s KILL "unrecprobe_$sig" > /dev/null; fi
        echo "SIG$sig during the first estimator run: container exit $(docker wait "unrecprobe_$sig")" | tee -a "$OUT/fault_probes.log"
        docker logs "unrecprobe_$sig" 2>&1 | tail -3 | tee -a "$OUT/fault_probes.log"
        docker rm -f "unrecprobe_$sig" > /dev/null
        peek "$L" | tee -a "$OUT/fault_probes.log"
    done
    echo "== deliverable with the runner's uid: read-only after _expose_estimator" | tee -a "$OUT/fault_probes.log"
    docker run --rm --network none -v "$EV/probe_readonly.py:/probe_readonly.py:ro" $VIMG python3 /probe_readonly.py 2>&1 | tee -a "$OUT/fault_probes.log"
    echo "== regeneration"
    docker run --rm --network none -v "$TASK/environment/data:/devdata:ro" $VIMG bash -c '
python3 /tests/generate_data.py /tmp/regen > /dev/null || exit 3
echo "hidden files: $(find /tmp/regen/tests/data -name "hidden_*.csv" | wc -l)"
diff -r /tmp/regen/tests/data /tests/data -x isolation_check.py && echo "hidden files and ground_truth.json: identical"
diff -r /tmp/regen/environment/data /devdata && echo "development files: identical"
sha256sum /tests/data/ground_truth.json
python3 -c "import numpy, scipy; print(\"numpy\", numpy.__version__, \"scipy\", scipy.__version__)"' 2>&1 | tee "$OUT/regeneration.log"
    echo "STREAM B DONE"
    ;;
C)
    docker run --rm --network none $VIMG python3 /tests/isolation_check.py > "$OUT/isolation_check.log" 2>&1
    echo "isolation exit $?"; tail -14 "$OUT/isolation_check.log" | cut -c1-150
    ;;
R)  # further verifier runs on the existing oracle artifact: bash final_validation.sh R <n> [<n> ...]
    shift; for r in "$@"; do det_run "$r"; done; echo "RUNS $* DONE"
    ;;
*) echo "usage: bash final_validation.sh build|A|B|C|R <n> ..."; exit 2 ;;
esac
