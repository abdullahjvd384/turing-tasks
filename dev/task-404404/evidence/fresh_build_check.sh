#!/bin/bash
# Fresh-build check of #404404 (signed-flow-reflexivity), native Docker Desktop on Windows (Git Bash, no bind
# mounts). Builds both images with --no-cache --pull exactly as the platform does (tags :fresh), compares every
# installed distribution and every installed file (bytecode excluded) with the validated images of the final
# validation (tags :local, run_v101.sh), then runs the offline oracle and the real verifier on the fresh images, and
# the package controls on the fresh verifier image. Results: dev/task-404404/evidence/logs/fresh_build/.
# usage: bash dev/task-404404/evidence/fresh_build_check.sh   (after run_v101.sh; Docker Desktop up)
set -u
export MSYS_NO_PATHCONV=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
HERE=$(cd "$(dirname "$0")" && pwd -W)
ROOT=$(cd "$(dirname "$0")/../../.." && pwd -W)
TASK=$ROOT/tasks/task-404404
EVS=$TASK/solution/evidence
OUT=$HERE/logs/fresh_build
PY=${PY:-$ROOT/.venv/Scripts/python.exe}
OLDV=signed404404-verifier:local; OLDA=signed404404-agent:local
NEWV=signed404404-verifier:fresh; NEWA=signed404404-agent:fresh
CPUSET=${CPUSET:-0,1}
mkdir -p "$OUT"
LOG=$OUT/fresh_build.log
echo "== fresh builds (--no-cache --pull) $(date)" | tee "$LOG"
docker build --no-cache --pull -q -t $NEWA "$TASK/environment" >> "$LOG" 2>&1 || { echo "agent build failed"; exit 1; }
docker build --no-cache --pull -q -t $NEWV "$TASK/tests" >> "$LOG" 2>&1 || { echo "verifier build failed"; exit 1; }
inv() {   # every distribution with its version, and sha256 of every installed file except bytecode, as root
    docker run --rm --network none -e PYTHONPATH=/opt/verifier-site "$1" bash -c '
python3 -c "import importlib.metadata as md; [print(\"dist\", d.metadata[\"Name\"], d.version) for d in sorted(md.distributions(), key=lambda d: d.metadata[\"Name\"].lower())]"
for d in /usr/local/lib/python3.11/site-packages /opt/verifier-site; do [ -d $d ] && find $d -type f ! -name "*.pyc" ! -name RECORD ! -name INSTALLER ! -name direct_url.json -print0 | sort -z | xargs -0 sha256sum; done
stat -c "%a %U %n" /opt/verifier-site /usr/local/lib/python3.11/ensurepip/_bundled 2>/dev/null; true'
}
for pair in "agent $OLDA $NEWA" "verifier $OLDV $NEWV"; do
    set -- $pair
    inv $2 > "$OUT/$1_old.txt"; inv $3 > "$OUT/$1_new.txt"
    grep ^dist "$OUT/$1_new.txt" | sed "s/^/$1 fresh: /" | tee -a "$LOG"
    if diff "$OUT/$1_old.txt" "$OUT/$1_new.txt" > "$OUT/$1_diff.txt"; then
        echo "$1 image: distributions and $(grep -vc '^dist\|^[0-7][0-7][0-7] ' "$OUT/$1_new.txt") installed files identical to the validated image" | tee -a "$LOG"
    else
        echo "$1 image DIFFERS from the validated image:" | tee -a "$LOG"; head -20 "$OUT/$1_diff.txt" | tee -a "$LOG"
    fi
done
echo "== offline oracle run on the fresh agent image $(date)" | tee -a "$LOG"
AGENT_IMAGE=$NEWA CPUSET=$CPUSET "$PY" "$EVS/offline_oracle.py" "$TASK" "$OUT/oracle_artifact" "$OUT/offline_oracle.txt" > /dev/null
echo "offline oracle: exit $? ($(sed -n 3p "$OUT/offline_oracle.txt"))" | tee -a "$LOG"
if [ -s "$EVS/offline_oracle.txt" ]; then
    diff <(grep '^dataset_' "$OUT/offline_oracle.txt") <(grep '^dataset_' "$EVS/offline_oracle.txt") > /dev/null \
        && echo "solve.sh outputs identical to the final validation (offline_oracle.txt)" | tee -a "$LOG" \
        || echo "solve.sh outputs DIFFER from the final validation" | tee -a "$LOG"
fi
echo "== verifier run on the fresh verifier image $(date)" | tee -a "$LOG"
VERIFIER_IMAGE=$NEWV CPUSET=$CPUSET "$PY" "$EVS/verifier_runs.py" "$TASK" "$OUT/oracle_artifact" "$OUT" fresh_run | tee -a "$LOG"
if [ -s "$HERE/logs/v101/determinism/run_1/diagnostics.json" ]; then
    cmp -s "$OUT/fresh_run/diagnostics.json" "$HERE/logs/v101/determinism/run_1/diagnostics.json" \
        && echo "diagnostics.json identical to the final validation (determinism/run_1)" | tee -a "$LOG" \
        || echo "diagnostics.json DIFFERS from determinism/run_1" | tee -a "$LOG"
fi
echo "== package controls on the fresh verifier image $(date)" | tee -a "$LOG"
VERIFIER_IMAGE=$NEWV CPUSETS=$CPUSET SKIP_BUILD=1 CONTROLS_OUT="$OUT/control_results_fresh.json" CONTROLS_LOGS="$OUT/controls" \
    "$PY" "$EVS/run_controls.py" "$TASK" nop unlisted_package direct_dependency site_bypass isolated_bypass guard_strip \
    ensurepip_wheel empty_workdir 2>&1 | grep -E "reward=.*expected=|as expected" | tee -a "$LOG"
echo "FRESH BUILD CHECK DONE $(date)" | tee -a "$LOG"
