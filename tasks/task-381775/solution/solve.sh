#!/bin/bash
set -euo pipefail
cd /root

mkdir -p /root/estimator
cp /solution/estimate.py /root/estimator/estimate.py

# Exercise the estimator on the development sites
for d in /root/data/site_*; do
    python3 /root/estimator/estimate.py --data-dir "$d" --output "/tmp/$(basename "$d").json"
    echo "$(basename "$d"): $(cat "/tmp/$(basename "$d").json" | tr -d '\n ')"
done
