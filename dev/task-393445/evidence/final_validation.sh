#!/bin/bash
# Final-version validation of #393445 with the real images, Docker Desktop on Windows (Git Bash, no WSL, no bind mounts).
# Thin driver: the work is done by the stdlib-only Python scripts next to this file (docker create / cp / start).
#   build      both images from the current task folder (needs tests/data and environment/data)
#   A          offline oracle run (agent image, --network none, solve.sh) -> work/oracle_artifact, then verifier runs 1-3
#   R n ...    further verifier runs on the existing oracle artifact (normally: R 4 5, after B)
#   B          controls (replay + live alternatives, run_controls.py), reward fault probes, read-only probe, regeneration
#   C          exit-path isolation check; last, on an idle Docker host (it waits until no container runs)
#   compare    compare_runs.py: five identical runs, alternatives, controls -> logs/final/alternatives_and_runs.txt
# Each stream runs its containers one after another; run at most TWO streams at once (A and B), never more. Every
# container start also waits until fewer than SLC_MAX_CONTAINERS (default 2) containers run, counting other sessions.
# usage (Git Bash): bash dev/task-393445/evidence/final_validation.sh build|A|B|C|compare|R <n> ...
set -u
export MSYS_NO_PATHCONV=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 PYTHONUNBUFFERED=1
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
winpath() { (cd "$1" && { pwd -W 2>/dev/null || pwd; }); }     # C:/Users/... (forward slashes; docker and Python accept it)
EV=$(winpath "$HERE")
REPO=$(winpath "$HERE/../../..")
TASK=$REPO/tasks/task-393445
OUT=$EV/logs/final
W=$EV/work                                  # host-side working folder (never a mktemp path: docker cp maps those to C:\tmp)
VIMG=slc-verifier:local
AIMG=slc-agent:local
PY=$REPO/.venv/Scripts/python.exe
[ -x "$PY" ] || PY=python
mkdir -p "$W" "$OUT"

need_docker() { docker info > /dev/null 2>&1 || { echo "Docker is not running (start Docker Desktop; docker info)"; exit 1; }; }
need_images() { for i in $VIMG $AIMG; do docker image inspect "$i" > /dev/null 2>&1 || { echo "image $i missing: run build"; exit 1; }; done; }

case "${1:-}" in
build)
    need_docker
    for d in "$TASK/tests/data" "$TASK/environment/data"; do
        [ -d "$d" ] || { echo "missing $d: generate the shipped data first"; exit 1; }
    done
    docker build -t $VIMG "$TASK/tests" > "$OUT/build_verifier.log" 2>&1 || { tail -20 "$OUT/build_verifier.log"; exit 1; }
    docker build -t $AIMG "$TASK/environment" > "$OUT/build_agent.log" 2>&1 || { tail -20 "$OUT/build_agent.log"; exit 1; }
    { date -u +"built %Y-%m-%dT%H:%M:%SZ"
      for i in $VIMG $AIMG; do echo "$i $(docker image inspect -f '{{.Id}} {{.Size}}' "$i")"; done
      (cd "$TASK" && sha256sum tests/Dockerfile tests/test.sh tests/test_state.py tests/generate_data.py \
          tests/isolation_check.py tests/data/ground_truth.json environment/Dockerfile solution/estimate.py solution/solve.sh)
    } | tee "$OUT/images.log"
    ;;
A)
    need_docker; need_images
    echo "== offline oracle run (agent image, --network none, 2 CPUs, 4096 MB)"
    "$PY" "$EV/oracle_offline.py" "$TASK" "$W/oracle_artifact" "$OUT/offline_oracle.log" || { echo "offline oracle FAILED"; exit 1; }
    : > "$OUT/determinism.log"
    "$PY" "$EV/verifier_runs.py" "$W/oracle_artifact" "$OUT" 1 2 3
    echo "STREAM A DONE (then: R 4 5)"
    ;;
R)  # further verifier runs on the existing oracle artifact: bash final_validation.sh R <n> [<n> ...]
    shift; [ $# -gt 0 ] || { echo "usage: R <n> [<n> ...]"; exit 2; }
    need_docker; need_images
    [ -f "$W/oracle_artifact/estimate.py" ] || { echo "no oracle artifact: run A first"; exit 1; }
    "$PY" "$EV/verifier_runs.py" "$W/oracle_artifact" "$OUT" "$@"
    echo "RUNS $* DONE"
    ;;
B)
    need_docker; need_images
    export CONTROLS_OUT=${CONTROLS_OUT:-control_results.json}
    "$PY" "$EV/run_controls.py" "$TASK" ${CONTROLS:-nop poisson_only fixed_answer permuted read_truth symlink_truth \
        write_reward reward_daemon extra_key string_numbers duplicate_key negative_zero crash_after_output needs_network \
        unlisted_package direct_dependency lingering_process state_carry empty_workdir beta0 nocm beta_mid smoother_w2 \
        smoother_w8 independent exact_variant} 2>&1 | tee -a "$OUT/controls.log"
    [ -n "${SKIP_PROBES:-}" ] && { echo "STREAM B DONE (probes skipped)"; exit 0; }
    "$PY" "$EV/probes.py" "$TASK" "$OUT" faults regen
    echo "STREAM B DONE"
    ;;
C)
    need_docker; need_images
    "$PY" "$EV/probes.py" "$TASK" "$OUT" isolation
    echo "isolation exit $?"
    ;;
compare)
    "$PY" "$EV/compare_runs.py" "$OUT" "$TASK"
    ;;
*) echo "usage: bash final_validation.sh build|A|B|C|compare|R <n> ..."; exit 2 ;;
esac
