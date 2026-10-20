#!/bin/bash
# usage: bash regen.sh   (inside WSL) regenerates every claim file in the verifier image and compares byte for byte
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
docker run --rm --network none -v "$REPO/tasks/task-392871/environment/data:/devdata:ro" latentfail-verifier:local bash -c '
python3 /tests/generate_data.py /tmp/regen > /dev/null || exit 3
diff -r /tmp/regen/hidden /tests/data --exclude=generate_data.py && echo "hidden files and ground_truth.json: identical"
diff -r /tmp/regen/dev /devdata && echo "development files: identical"
ls /tmp/regen/hidden /tmp/regen/dev | tr "\n" " "; echo
sha256sum /tests/data/ground_truth.json
python3 -c "import numpy, scipy; print(\"numpy\", numpy.__version__, \"scipy\", scipy.__version__)"'
