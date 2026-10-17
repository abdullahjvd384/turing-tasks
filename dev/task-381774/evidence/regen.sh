#!/bin/bash
# Regenerate every dataset inside the verifier image with the shipped generator and compare the hidden
# files and ground_truth.json byte for byte. usage (WSL): bash regen.sh
docker run --rm --network none roughvol-verifier:local bash -c '
python3 /tests/generate_data.py /tmp/regen > /dev/null && cd /tmp/regen/tests/data &&
for d in hidden_*; do cmp -s $d/hidden_prices.csv.gz /tests/data/$d/hidden_prices.csv.gz && echo "same $d/hidden_prices.csv.gz" || echo "DIFF $d/hidden_prices.csv.gz"; done;
cmp -s ground_truth.json /tests/data/ground_truth.json && echo "same ground_truth.json" || echo "DIFF ground_truth.json"; sha256sum /tests/data/ground_truth.json; python3 -c "import numpy, scipy; print(numpy.__version__, scipy.__version__)"'
