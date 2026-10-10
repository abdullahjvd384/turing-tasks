#!/bin/bash
# Regenerate every dataset of #382876 into the task folder and ship the generator with the tests.
# usage: bash dev/task-382876/provenance/install_data.sh   (from the repo root; any Python with numpy/scipy)
set -euo pipefail
PY=${PY:-.venv/Scripts/python.exe}
TASK=tasks/task-382876
TMP=$(mktemp -d)
PYTHONDONTWRITEBYTECODE=1 "$PY" dev/task-382876/provenance/generate_data.py "$TMP" > /dev/null
rm -rf "$TASK/environment/data" "$TASK/tests/data"
mkdir -p "$TASK/environment/data" "$TASK/tests/data"
cp -r "$TMP"/dev/outbreak_* "$TASK/environment/data/"
cp -r "$TMP"/hidden/hidden_* "$TASK/tests/data/"
cp "$TMP/hidden/ground_truth.json" "$TASK/tests/data/"
cp "$TMP/dev_truth.json" dev/task-382876/provenance/dev_truth.json
cp dev/task-382876/provenance/generate_data.py "$TASK/tests/generate_data.py"
rm -rf "$TMP"
find "$TASK" -name __pycache__ -prune -exec rm -rf {} +
echo "installed:"; ls "$TASK/environment/data" "$TASK/tests/data"
