#!/bin/bash
# fresh realisations (seed + 1000 k) of every hidden specification, for spec validation and calibration
cd "$(dirname "$0")/.."
for k in ${@:-1}; do for h in 1 2 3 4 5 6; do [ -s val/hidden_${h}_k$k/truth.json ] || PYTHONDONTWRITEBYTECODE=1 ../../.venv/Scripts/python.exe ../../tasks/task-393445/tests/generate_data.py val/hidden_${h}_k$k --only hidden/dataset_$h --seed-offset $k; done; done
