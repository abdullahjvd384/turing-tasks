#!/bin/bash
# usage (inside WSL): bash grade_trial.sh <trial directory holding estimator/>
#   optional env: SETS='hidden_[456]' (glob of sets to run, default all), OUT_NAME (default grades.jsonl),
#                 NO_VERIFIER=1 (skip the official test.sh pass)
# Runs the trial's estimator on every hidden literature inside the verifier image, prints the raw
# estimates with the truth as JSON lines, then runs the official verifier (test.sh).
set -uo pipefail
T=$1
IMG=selpub-verifier:local
SETS=${SETS:-hidden_*}
OUT=$T/${OUT_NAME:-grades.jsonl}; : > "$OUT"
docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m -v "$T/estimator:/root/estimator:ro" $IMG bash -c "
  for d in /tests/data/$SETS/; do n=\$(basename \$d); w=\$(mktemp -d); mkdir \$w/data; cp \$d/hidden_studies.csv \$w/data/studies.csv;
    s=\$(date +%s); cd \$w; timeout 600 python3 /root/estimator/estimate.py --data-dir \$w/data --output \$w/out.json > /dev/null 2> \$w/err; rc=\$?;
    echo \"{\\\"set\\\": \\\"\$n\\\", \\\"rc\\\": \$rc, \\\"sec\\\": \$((\$(date +%s)-s)), \\\"out\\\": \$(cat \$w/out.json 2>/dev/null || echo null), \\\"truth\\\": \$(python3 -c \"import json;print(json.dumps(json.load(open('/tests/data/ground_truth.json'))['\$n']))\")}\";
  done" >> "$OUT"
cat "$OUT"
[ -n "${NO_VERIFIER:-}" ] && exit 0
L=/tmp/selpub_trial_logs_$$; mkdir -p $L && chmod 777 $L
docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m -v "$T/estimator:/root/estimator:ro" -v $L:/logs/verifier $IMG bash /tests/test.sh 2>&1 | grep -E "^(FAILED|PASSED)|passed|failed" | tail -20 | tee "$T/verifier.log"
echo "official reward: $(cat $L/reward.txt 2>/dev/null)" | tee -a "$T/verifier.log"
