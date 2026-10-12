#!/bin/bash
# Run the controls from WSL; the repository root is taken from this script's location.
R=$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)
for i in 1 2 3; do timeout 60 docker info >/dev/null 2>&1 && break; done
cd ~ && python3 -u $R/dev/task-382828/evidence/run_controls.py $R/tasks/task-382828 "$@"
