#!/bin/bash
# Generator reproduction check inside the verifier image (run after controls.sh has built it).
docker run --rm --network none prefsamp-verifier:local bash -c '
python3 /tests/generate_data.py /tmp/regen > /dev/null && cd /tmp/regen/hidden &&
for d in hidden_*; do for f in samples.csv roads.csv site.json; do cmp -s $d/hidden_$f /tests/data/$d/hidden_$f && echo "same $d/hidden_$f" || echo "DIFF $d/hidden_$f"; done; done;
cmp -s ground_truth.json /tests/data/ground_truth.json && echo "same ground_truth.json" || echo "DIFF ground_truth.json"; sha256sum /tests/data/ground_truth.json; python3 -c "import numpy, scipy; print(numpy.__version__, scipy.__version__)"'
