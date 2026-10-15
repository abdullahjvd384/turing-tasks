#!/bin/bash
# usage (inside WSL): bash grade_trial.sh <trial_dir>   (trial_dir holds estimator/estimate.py)
# Runs the trial's estimator on every hidden record inside the verifier image (2 CPUs, 4 GB, no
# network, 600 s) and prints one JSON line per record; then runs the official verifier (test.sh).
set -uo pipefail
T=${1:?trial dir}
IMG=rainfall-verifier:local
OUT=$T/grades.jsonl; : > "$OUT"
docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m -v "$T/estimator:/root/estimator:ro" $IMG bash -c '
  for d in /tests/data/hidden_*/; do n=$(basename $d); w=$(mktemp -d); mkdir $w/data; cp $d/hidden_depths.csv $w/data/depths.csv;
    s=$(date +%s); cd $w; timeout 600 python3 /root/estimator/estimate.py --data-dir $w/data --output $w/out.json > /dev/null 2> $w/err; rc=$?;
    echo "{\"set\": \"$n\", \"rc\": $rc, \"sec\": $(($(date +%s)-s)), \"out\": $(cat $w/out.json 2>/dev/null || echo null), \"truth\": $(python3 -c "import json;print(json.dumps(json.load(open(\"/tests/data/ground_truth.json\"))[\"$n\"]))")}";
  done' >> "$OUT"
cat "$OUT"
L=/tmp/trial_logs_$(basename "$T"); mkdir -p "$L" && chmod 777 "$L" && rm -f "${L:?}"/reward.json "${L:?}"/reward.txt "${L:?}"/ctrf.json
docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m -v "$T/estimator:/root/estimator:ro" -v "$L:/logs/verifier" $IMG bash /tests/test.sh 2>&1 | grep -E "^(FAILED|PASSED)|passed|failed" | tail -20
echo "official reward: $(cat "$L/reward.txt" 2>/dev/null)"
