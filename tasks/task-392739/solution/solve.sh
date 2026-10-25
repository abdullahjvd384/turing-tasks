#!/bin/bash
set -euo pipefail
cd /root

mkdir -p /root/mixing
cp /solution/estimate.py /root/mixing/identify.py

# Exercise the program on the development datasets
for d in /root/data/dataset_*; do
    python3 /root/mixing/identify.py --data-dir "$d" --output "/tmp/$(basename "$d").json"
    echo "$(basename "$d"): num_sources $(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['num_sources'])" "/tmp/$(basename "$d").json")"
done
