#!/bin/bash
# Byte-for-byte regeneration check inside the verifier image (run in WSL).
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-404499
docker run --rm --network none -v "$TASK/environment/data:/devdata:ro" bars404499-verifier:local bash -c '
python3 /tests/generate_data.py /tmp/regen > /dev/null || exit 3
echo "hidden files: $(find /tmp/regen/tests/data -name "hidden_*.csv" | wc -l)"
diff -r /tmp/regen/tests/data /tests/data -x isolation_check.py && echo "hidden files and ground_truth.json: identical"
diff -r /tmp/regen/environment/data /devdata && echo "development files: identical"
sha256sum /tests/data/ground_truth.json
python3 -c "import numpy, scipy; print(\"numpy\", numpy.__version__, \"scipy\", scipy.__version__)"'
