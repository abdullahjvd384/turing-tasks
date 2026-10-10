#!/bin/bash
set -euo pipefail
cd /root

mkdir -p /root/estimator
cp /solution/estimate.py /root/estimator/estimate.py

# Exercise the estimator on the development line lists
for d in /root/data/outbreak_*; do
    python3 /root/estimator/estimate.py --data-dir "$d" --output "/tmp/$(basename "$d").json"
    echo "$(basename "$d"): $(tr -d '\n' < "/tmp/$(basename "$d").json")"
done
