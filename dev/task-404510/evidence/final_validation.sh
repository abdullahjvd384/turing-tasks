#!/bin/bash
# Final-version validation of #404510 (masked-aftershock-triggering) with the real images. Runs inside WSL (Linux
# docker of Docker Desktop's WSL integration; the PATH filter below drops the Windows docker.exe), called as
#   MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-404510/evidence/final_validation.sh <stage>
# Stages (at most TWO verifier streams at once on the laptop):
#   build  both images from the current folder (mat-verifier:local, mat-agent:local)
#   A      offline oracle run (agent image, --network none, 2 CPUs, 4096 MB, solution/solve.sh) -> the oracle artifact,
#          then five verifier runs on that identical artifact -> determinism/run_k/{reward.txt,ctrf.json,
#          diagnostics.json,pytest_stdout.txt} (DET_RUNS="1 2" etc. runs a subset; the artifact must exist for R)
#   B1/B2  the controls in two balanced halves (run_controls.py; CONTROLS_OUT control_results_b1/_b2.json)
#   B      a custom list: CONTROLS="..." [CONTROLS_OUT=...] bash final_validation.sh B
#   P      reward fault probes (collection error, short session bound, SIGTERM, SIGKILL), the read-only probe and the
#          in-image regeneration check
#   C      exit-path isolation check; run it last, alone, on an idle Docker VM (its CPU probe needs free CPUs)
#   S      compare_runs.py (determinism, live alternatives, controls) -> logs/final/compare_runs.txt
#   R      further verifier runs on the existing oracle artifact: bash final_validation.sh R <n> [<n> ...]
# Order: build; A || B1; B2 || P; C; S.
set -u
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
REPO=${REPO:-/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks}
EV=$REPO/dev/task-404510/evidence
TASK=$REPO/tasks/task-404510
W=$HOME/mat-final
OUT=$EV/logs/final
DET=$EV/determinism
VIMG=mat-verifier:local
AIMG=mat-agent:local
mkdir -p "$W" "$OUT" "$DET"
RES="--cpus 2 --memory 4096m --memory-swap 4096m"
# controls in two halves: one live alternative in each, the cheap exploit and replay controls spread over both
B1_LIST="independent nop poisson_only fixed_answer permuted negative_zero read_truth symlink_truth write_reward reward_daemon extra_key duplicate_key naive thinned nolevel"
B2_LIST="exact_variant string_numbers crash_after_output needs_network unlisted_package direct_dependency lingering_process state_carry empty_workdir smoother_w2 smoother_w20 highcut"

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
    [ -f "$W/oracle_artifact/estimate.py" ] || { echo "no oracle artifact in $W/oracle_artifact: run stage A"; exit 1; }
    t0=$(date +%s)
    rc=$(verify "$W/oracle_artifact" "$W/det_$r")
    echo "verifier run $r: docker exit $rc, $(( $(date +%s) - t0 )) s, reward $(cat "$W/det_$r/reward.txt" 2>/dev/null), reward.json present: $([ -e "$W/det_$r/reward.json" ] && echo yes || echo no)" | tee -a "$OUT/determinism.log"
    rm -rf "$DET/run_$r"; mkdir -p "$DET/run_$r"
    cp "$W/det_$r/reward.txt" "$W/det_$r/ctrf.json" "$W/det_$r/diagnostics.json" "$DET/run_$r/" 2>/dev/null
    cp "$W/det_$r.stdout" "$DET/run_$r/pytest_stdout.txt"
}
controls() { # controls <list> <results file>
    cd "$EV"
    export CONTROLS_TMP=$HOME/mat-controls PYTHONDONTWRITEBYTECODE=1 CONTROLS_OUT=$2 SKIP_BUILD=1
    mkdir -p "$CONTROLS_TMP"
    python3 run_controls.py "$TASK" $1 2>&1 | tee -a "$OUT/controls_${2%.json}.log"
}

case "${1:-}" in
build)
    docker build -q -t $VIMG "$TASK/tests" || exit 1
    docker build -q -t $AIMG "$TASK/environment" || exit 1
    docker images --format '{{.Repository}}:{{.Tag}} {{.ID}} {{.Size}}' | grep mat- | tee "$OUT/images.log"
    ;;
A)
    [ -f "$TASK/solution/solve.sh" ] || { echo "missing $TASK/solution/solve.sh"; exit 1; }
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
    for r in ${DET_RUNS:-1 2 3 4 5}; do det_run $r; done
    echo "STREAM A DONE"
    ;;
B1) controls "$B1_LIST" control_results_b1.json; echo "STREAM B1 DONE" ;;
B2) controls "$B2_LIST" control_results_b2.json; echo "STREAM B2 DONE" ;;
B)  controls "${CONTROLS:?set CONTROLS=\"name ...\"}" "${CONTROLS_OUT:-control_results.json}"; echo "STREAM B DONE" ;;
P)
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
    # 3./4. the verifier is stopped from outside 90 s into the session (SIGTERM, then SIGKILL)
    for sig in TERM KILL; do
        L="$W/probe_$sig"; rootclean "$L"; mkdir -p "$L"; chmod 0777 "$L"
        docker rm -f "matprobe_$sig" > /dev/null 2>&1
        docker run -d --name "matprobe_$sig" --network none $RES -v "$W/oracle_src:/root/estimator:ro" -v "$L:/logs/verifier" \
            $VIMG bash /tests/test.sh > /dev/null
        sleep 90
        if [ $sig = TERM ]; then docker stop -t 30 "matprobe_$sig" > /dev/null; else docker kill -s KILL "matprobe_$sig" > /dev/null; fi
        echo "SIG$sig 90 s into the verifier session: container exit $(docker wait "matprobe_$sig")" | tee -a "$OUT/fault_probes.log"
        docker logs "matprobe_$sig" 2>&1 | tail -3 | tee -a "$OUT/fault_probes.log"
        docker rm -f "matprobe_$sig" > /dev/null
        peek "$L" | tee -a "$OUT/fault_probes.log"
    done
    echo "== deliverable with the runner's uid: read-only after _expose_estimator" | tee -a "$OUT/fault_probes.log"
    docker run --rm --network none -v "$EV/probe_readonly.py:/probe_readonly.py:ro" $VIMG python3 /probe_readonly.py 2>&1 | tee -a "$OUT/fault_probes.log"
    echo "== regeneration"
    docker run --rm --network none -v "$TASK/environment/data:/devdata:ro" $VIMG bash -c '
python3 /tests/generate_data.py /tmp/regen > /dev/null || exit 3
echo "hidden files: $(find /tmp/regen/tests/data -name "hidden_*.csv" | wc -l), development files: $(find /tmp/regen/environment/data -name "*.csv" | wc -l)"
diff -r /tmp/regen/tests/data /tests/data && echo "hidden files and ground_truth.json: identical"
diff -r /tmp/regen/environment/data /devdata && echo "development files: identical"
(cd /tests/data && find . -type f | sort | xargs sha256sum)
(cd /devdata && find . -type f | sort | xargs sha256sum)
python3 -c "import numpy, scipy; print(\"numpy\", numpy.__version__, \"scipy\", scipy.__version__)"' 2>&1 | tee "$OUT/regeneration.log"
    echo "STREAM P DONE"
    ;;
C)
    docker run --rm --network none $VIMG python3 /tests/isolation_check.py > "$OUT/isolation_check.log" 2>&1
    echo "isolation exit $?"; tail -14 "$OUT/isolation_check.log" | cut -c1-150
    ;;
S)
    cd "$EV" && python3 compare_runs.py 2>&1 | tee "$OUT/compare_runs.txt"
    ;;
R)
    shift; for r in "$@"; do det_run "$r"; done; echo "RUNS $* DONE"
    ;;
*) echo "usage: bash final_validation.sh build|A|B1|B2|B|P|C|S|R <n> ..."; exit 2 ;;
esac
