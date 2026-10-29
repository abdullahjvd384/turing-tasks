#!/bin/bash
# Build the verifier image, check regeneration byte for byte inside it, run the exit-path isolation check.
# usage (Git Bash or WSL, docker on PATH): bash image_checks.sh
set -u
export MSYS_NO_PATHCONV=1
EV=$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)
TASK=$(cd "$(dirname "$0")/../../../tasks/task-393492" && (pwd -W 2>/dev/null || pwd))
SEV="$TASK/solution/evidence"
mkdir -p "$EV/logs"
docker build -q -t catalog-verifier:local "$TASK/tests" || exit 1
echo "== regeneration"
docker run --rm --network none -v "$TASK/environment/data:/devdata:ro" catalog-verifier:local bash -c '
mkdir -p /tmp/regen/tests && cp /tests/generate_data.py /tmp/regen/tests/ || exit 3
PYTHONDONTWRITEBYTECODE=1 python3 /tmp/regen/tests/generate_data.py /tmp/regen > /dev/null || exit 3
echo "hidden files: $(find /tmp/regen/tests/data -name "hidden_*" -type f | wc -l)"
diff -r /tmp/regen/tests/data /tests/data && echo "hidden files and ground_truth.json: identical"
diff -r /tmp/regen/environment/data /devdata && echo "development files: identical"
sha256sum /tests/data/ground_truth.json
python3 -c "import numpy, scipy, numba; print(\"numpy\", numpy.__version__, \"scipy\", scipy.__version__, \"numba\", numba.__version__)"'
echo "== isolation"
docker run --rm --network none -v "$SEV:/check:ro" catalog-verifier:local python3 /check/isolation_check.py > "$EV/logs/isolation_check.log" 2>&1
echo "isolation exit $?"; tail -3 "$EV/logs/isolation_check.log"
