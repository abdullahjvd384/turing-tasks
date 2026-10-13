#!/bin/bash
# Reproduce the hidden data and the ground truth inside the verifier image and compare byte for byte.
docker run --rm --network none selpub-verifier:local bash -c '
python3 /tests/generate_data.py /tmp/regen > /dev/null && cd /tmp/regen/hidden &&
for d in hidden_*; do cmp -s $d/hidden_studies.csv /tests/data/$d/hidden_studies.csv && echo "same $d/hidden_studies.csv" || echo "DIFF $d/hidden_studies.csv"; done;
cmp -s ground_truth.json /tests/data/ground_truth.json && echo "same ground_truth.json" || echo "DIFF ground_truth.json"; sha256sum /tests/data/ground_truth.json; python3 -c "import numpy, scipy; print(numpy.__version__, scipy.__version__)"'
