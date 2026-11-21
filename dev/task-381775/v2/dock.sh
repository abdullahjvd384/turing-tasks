#!/bin/bash
# Run runfit.py jobs inside the agent image (Linux, the pinned stack). No bind mounts: code and data go in with
# docker cp, outputs come out the same way.
# usage: bash dock.sh JOBS NPAR THREADS [NAME]
#   JOBS lines: METHOD DATA OUT_STEM (paths relative to dev/task-381775/v2); NPAR fits at once, THREADS numba
#   threads each; the container gets NPAR x THREADS CPUs.
set -u
export MSYS_NO_PATHCONV=1
HERE=$(cd "$(dirname "$0")" && pwd)
HW=$(cd "$(dirname "$0")" && pwd -W)
ROOT=$(cd "$HERE/../../.." && pwd)
JOBS=$1; NPAR=$2; THR=$3; NAME=${4:-fit381775-$(date +%s)}
STAGE=$(mktemp -d "$HERE/.dstage_XXXX")
W=$STAGE/work
mkdir -p "$W/tasks/task-381775/solution/evidence" "$W/dev/task-381775/v2/logs"
cp "$ROOT/tasks/task-381775/solution/estimate.py" "$W/tasks/task-381775/solution/"
cp "$ROOT/tasks/task-381775/solution/evidence/"{fine_variant.py,grid_comparator.py,ou_level.py} "$W/tasks/task-381775/solution/evidence/"
cp "$HERE/runfit.py" "$W/dev/task-381775/v2/"
cp "$HERE/$JOBS" "$W/dev/task-381775/v2/jobs.txt"
for d in $(awk '{print $2}' "$HERE/$JOBS" | sort -u); do mkdir -p "$W/dev/task-381775/v2/$(dirname $d)"; cp -r "$HERE/$d" "$W/dev/task-381775/v2/$d"; done
for o in $(awk '{print $3}' "$HERE/$JOBS" | xargs -n1 dirname | sort -u); do mkdir -p "$W/dev/task-381775/v2/$o" "$HERE/$o"; done
cat > "$W/run.sh" <<'EOS'
cd /work/dev/task-381775/v2
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=$2 NUMBA_CACHE_DIR=/tmp/nc
one() { s=$(date +%s); n=$(echo $3 | tr / _); python3 runfit.py $1 $2 $3 > logs/$n.log 2>&1; echo "$3 rc=$? $(( $(date +%s)-s ))s"; }
export -f one
xargs -P "$1" -L 1 bash -c 'one $0 $1 $2' < jobs.txt
echo QUEUE DONE
EOS
docker rm -f "$NAME" > /dev/null 2>&1
docker create --name "$NAME" --network none --cpus $((NPAR * THR)) --memory 3300m remed381775-agent:local bash /work/run.sh "$NPAR" "$THR" > /dev/null
(cd "$STAGE" && tar cf - work) | docker cp - "$NAME:/"
docker start -a "$NAME"
ok=1
for o in $(awk '{print $3}' "$HERE/$JOBS" | xargs -n1 dirname | sort -u); do
    docker cp "$NAME:/work/dev/task-381775/v2/$o/." "$HW/$o/" || ok=0
done
docker cp "$NAME:/work/dev/task-381775/v2/logs/." "$HW/logs/" || ok=0
if [ $ok = 1 ]; then docker rm -f "$NAME" > /dev/null; else echo "COPY-OUT FAILED: container $NAME kept"; fi
case "$STAGE" in "$HERE"/.dstage_*) rm -rf "$STAGE" ;; esac
echo "DOCK DONE $NAME $(date)"
