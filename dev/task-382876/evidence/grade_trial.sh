#!/bin/bash
# usage (inside WSL): bash grade_trial.sh <trial_name>
# Runs the trial's estimator on the hidden sets of v1a and v1b inside the verifier image and prints
# the raw estimates as JSON lines; then runs the official verifier (test.sh) on the image's data.
set -uo pipefail
T=/mnt/c/Users/abdul/inc_trials/$1
REPO=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks
V1A=$REPO/.calib_tmp/inc382876/hidden_v1a
IMG=incubation-verifier:local
OUT=$T/grades.jsonl; : > "$OUT"
for ver in v1a v1b; do
  if [ $ver = v1a ]; then MNT="-v $V1A:/hdata:ro"; ROOT=/hdata; else MNT=""; ROOT=/tests/data; fi
  docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m -v "$T/estimator:/root/estimator:ro" $MNT $IMG bash -c "
    for d in $ROOT/hidden_*/; do n=\$(basename \$d); w=\$(mktemp -d); mkdir \$w/data; cp \$d/hidden_cases.csv \$w/data/cases.csv; cp \$d/hidden_study.json \$w/data/study.json;
      s=\$(date +%s); cd \$w; timeout 600 python3 /root/estimator/estimate.py --data-dir \$w/data --output \$w/out.json > /dev/null 2> \$w/err; rc=\$?;
      echo \"{\\\"ver\\\": \\\"$ver\\\", \\\"set\\\": \\\"\$n\\\", \\\"rc\\\": \$rc, \\\"sec\\\": \$((\$(date +%s)-s)), \\\"out\\\": \$(cat \$w/out.json 2>/dev/null || echo null), \\\"truth\\\": \$(python3 -c \"import json;print(json.dumps(json.load(open('$ROOT/ground_truth.json'))['\$n']))\")}\";
    done" >> "$OUT"
done
cat "$OUT"
mkdir -p /tmp/trial_logs_$1 && chmod 777 /tmp/trial_logs_$1 && rm -f /tmp/trial_logs_$1/*
docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m -v "$T/estimator:/root/estimator:ro" -v /tmp/trial_logs_$1:/logs/verifier $IMG bash /tests/test.sh 2>&1 | grep -E "^(FAILED|PASSED)|passed|failed" | tail -25
echo "official reward (v1b): $(cat /tmp/trial_logs_$1/reward.txt 2>/dev/null)"
