#!/bin/bash
set -euo pipefail
cd /root

mkdir -p /root/cohort
cp /solution/estimate.py /root/cohort/predict.py

# Exercise the program on the development datasets
for d in /root/data/dataset_*; do
    python3 /root/cohort/predict.py --data-dir "$d" --output "/tmp/$(basename "$d").json"
    echo "$(basename "$d"): $(cat "/tmp/$(basename "$d").json")"
done
