#!/bin/bash
# Fresh-build check of #392869 v1.0.1 (2026-11-11, after the platform oracle check failed: python-dateutil 4.0.0,
# resolved by the platform's fresh build, dropped six). Builds both images with --no-cache --pull exactly as the
# platform does, compares every installed distribution and every installed file (bytecode excluded) with the validated
# images of the v1.0.0 final validation, then runs the offline oracle and the real verifier on the fresh images, and
# the package controls.  usage (WSL): bash fresh_build_check.sh
set -u
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-392869/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392869
OUT=$EV/logs/fresh_build
W=$HOME/followon392869-fresh
OLDV=followon392869-verifier:local; OLDA=followon392869-agent:local
NEWV=followon392869-verifier:fresh; NEWA=followon392869-agent:fresh
RES="--cpus 2 --memory 4096m --memory-swap 4096m"
mkdir -p "$OUT" "$W"
echo "== fresh builds (--no-cache --pull)" | tee "$OUT/fresh_build.log"
docker build --no-cache --pull -q -t $NEWA "$TASK/environment" >> "$OUT/fresh_build.log" 2>&1 || { echo "agent build failed"; exit 1; }
docker build --no-cache --pull -q -t $NEWV "$TASK/tests" >> "$OUT/fresh_build.log" 2>&1 || { echo "verifier build failed"; exit 1; }
inv() {   # every distribution with its version, and sha256 of every installed file except bytecode, as root
    docker run --rm --network none -e PYTHONPATH=/opt/verifier-site "$1" bash -c '
python3 -c "import importlib.metadata as md; [print(\"dist\", d.metadata[\"Name\"], d.version) for d in sorted(md.distributions(), key=lambda d: d.metadata[\"Name\"].lower())]"
for d in /usr/local/lib/python3.11/site-packages /opt/verifier-site; do [ -d $d ] && find $d -type f ! -name "*.pyc" ! -name RECORD ! -name INSTALLER ! -name direct_url.json -print0 | sort -z | xargs -0 sha256sum; done
stat -c "%a %U %n" /opt/verifier-site /usr/local/lib/python3.11/ensurepip/_bundled 2>/dev/null'
}
for pair in "agent $OLDA $NEWA" "verifier $OLDV $NEWV"; do
    set -- $pair
    inv $2 > "$W/$1_old.txt"; inv $3 > "$W/$1_new.txt"
    grep ^dist "$W/$1_new.txt" | sed "s/^/$1 fresh: /" | tee -a "$OUT/fresh_build.log"
    if diff "$W/$1_old.txt" "$W/$1_new.txt" > "$W/$1_diff.txt"; then
        echo "$1 image: distributions and $(grep -vc '^dist\|^[0-7][0-7][0-7] ' "$W/$1_new.txt") installed files identical to the validated image" | tee -a "$OUT/fresh_build.log"
    else
        echo "$1 image DIFFERS from the validated image:" | tee -a "$OUT/fresh_build.log"; head -20 "$W/$1_diff.txt" | tee -a "$OUT/fresh_build.log"
    fi
done
echo "== offline oracle run on the fresh agent image" | tee -a "$OUT/fresh_build.log"
rm -rf "$W/oracle_artifact"; mkdir -p "$W/oracle_artifact"; t0=$(date +%s)
docker run --rm --network none $RES -v "$TASK/solution:/solution:ro" -v "$W/oracle_artifact:/root/estimator" \
    $NEWA bash /solution/solve.sh > "$OUT/offline_oracle.log" 2>&1
echo "offline oracle: exit $?, $(( $(date +%s) - t0 )) s" | tee -a "$OUT/fresh_build.log"
diff <(grep dataset_ "$OUT/offline_oracle.log") <(grep dataset_ "$EV/logs/final/offline_oracle.log") > /dev/null \
    && echo "oracle output identical to the v1.0.0 final validation" | tee -a "$OUT/fresh_build.log"
echo "== verifier run on the fresh verifier image" | tee -a "$OUT/fresh_build.log"
L="$W/verify"; rm -rf "$L"; mkdir -p "$L"; chmod 0777 "$L"; t0=$(date +%s)
docker run --rm --network none $RES -v "$W/oracle_artifact:/root/estimator:ro" -v "$L:/logs/verifier" \
    $NEWV bash /tests/test.sh > "$OUT/verifier_stdout.txt" 2>&1
echo "verifier: docker exit $?, $(( $(date +%s) - t0 )) s" | tee -a "$OUT/fresh_build.log"
docker run --rm --network none -v "$L:/l" -v "$OUT:/out" $NEWV bash -c 'echo "reward.txt = $(cat /l/reward.txt)"; python3 -c "
import json; t = json.load(open(\"/l/ctrf.json\"))[\"results\"][\"tests\"]
print(\"ctrf records\", len(t), \"passed\", sum(x[\"status\"] == \"passed\" for x in t))"; cp /l/diagnostics.json /l/ctrf.json /out/' \
    2>&1 | tee -a "$OUT/fresh_build.log"
grep -E "^(PASSED|FAILED|ERROR) " "$OUT/verifier_stdout.txt" | sort | uniq -c | awk '{print $2}' | sort | uniq -c | tee -a "$OUT/fresh_build.log"
echo "== package controls on the fresh verifier image" | tee -a "$OUT/fresh_build.log"
docker tag $OLDV followon392869-verifier:v100 >/dev/null     # keep the cached v1.0.0 image
docker tag $NEWV $OLDV >/dev/null      # run_controls.py uses followon392869-verifier:local
cd "$TASK/solution/evidence"
export CONTROLS_TMP=$HOME/followon392869-controls-fresh PYTHONDONTWRITEBYTECODE=1 CONTROLS_OUT=$OUT/control_results_fresh.json SKIP_BUILD=1
mkdir -p "$CONTROLS_TMP"
python3 run_controls.py "$TASK" nop unlisted_package direct_dependency site_bypass isolated_bypass guard_strip ensurepip_wheel empty_workdir 2>&1 \
    | grep -E "reward=.*expected=" | tee -a "$OUT/fresh_build.log"
echo "FRESH BUILD CHECK DONE"
