#!/bin/bash
set -euo pipefail
cd /root

mkdir -p /root/transit
cp /solution/estimate.py /root/transit/predict.py

# Exercise the program on the development datasets
for d in /root/data/dataset_*; do
    python3 /root/transit/predict.py --data-dir "$d" --output "/tmp/$(basename "$d").json"
    echo "$(basename "$d"): $(cat "/tmp/$(basename "$d").json")"
done
