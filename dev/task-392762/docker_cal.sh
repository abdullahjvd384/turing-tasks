#!/bin/bash
# Run laptop calibration fits (runfit.py jobs) inside the agent image (Linux, the pinned numpy / scipy / numba stack;
# about 4x faster than the Windows host). No bind mounts: code + data go in with docker cp, outputs come out the same way.
# usage: bash docker_cal.sh JOBS NPAR [NAME]   (JOBS lines: METHOD cal/data/X cal/out/Y, paths relative to dev/task-392762)
set -u
export MSYS_NO_PATHCONV=1
HERE=$(cd "$(dirname "$0")" && pwd)
HW=$(cd "$(dirname "$0")" && pwd -W)          # Windows form: docker cp needs it (MSYS_NO_PATHCONV)
ROOT=$(cd "$HERE/../.." && pwd)
JOBS=$1; NPAR=$2; NAME=${3:-cal392762-$(date +%s)}
STAGE=$(mktemp -d "$HERE/.dstage_XXXX")
W=$STAGE/work
mkdir -p "$W/tasks/task-392762/solution/evidence" "$W/tasks/task-393492/solution" "$W/dev/task-392762/cal/data" \
         "$W/dev/task-392762/cal/out" "$W/dev/task-392762/cal/logs"
cp "$ROOT/tasks/task-392762/solution/estimate.py" "$W/tasks/task-392762/solution/"
cp "$ROOT/tasks/task-392762/solution/evidence/"{alternatives.py,smoother_gpt.py} "$W/tasks/task-392762/solution/evidence/"
cp "$ROOT/tasks/task-393492/solution/estimate.py" "$W/tasks/task-393492/solution/"
cp "$HERE/runfit.py" "$W/dev/task-392762/"
cp "$HERE/$JOBS" "$W/dev/task-392762/jobs.txt"
for d in $(awk '{print $2}' "$HERE/$JOBS" | sort -u); do cp -r "$HERE/$d" "$W/dev/task-392762/$d"; done
cat > "$W/run.sh" <<'EOF'
cd /work/dev/task-392762
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/nc
one() { s=$(date +%s); n=$(basename $3); python3 runfit.py $1 $2 $3 > cal/logs/$n.log 2>&1; echo "$n rc=$? $(( $(date +%s)-s ))s"; }
export -f one
xargs -P "$1" -L 1 bash -c 'one $0 $1 $2' < jobs.txt
echo QUEUE DONE
EOF
docker rm -f "$NAME" > /dev/null 2>&1
docker create --name "$NAME" --network none --cpus "$NPAR" --memory 3400m anticip392762-agent:local bash /work/run.sh "$NPAR" > /dev/null
(cd "$STAGE" && tar cf - work) | docker cp - "$NAME:/"
docker start -a "$NAME"
if docker cp "$NAME:/work/dev/task-392762/cal/out/." "$HW/cal/out/" && docker cp "$NAME:/work/dev/task-392762/cal/logs/." "$HW/cal/logs/"; then
    docker rm -f "$NAME" > /dev/null
else
    echo "COPY-OUT FAILED: container $NAME kept (copy /work/dev/task-392762/cal/out by hand)"
fi
case "$STAGE" in "$HERE"/.dstage_*) rm -rf "$STAGE" ;; esac
echo "DOCKER CAL DONE $(date)"
