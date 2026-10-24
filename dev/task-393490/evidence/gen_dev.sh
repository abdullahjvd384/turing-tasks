#!/bin/bash
set -eu
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490
docker run --rm -e PYTHONDONTWRITEBYTECODE=1 -v "$TASK":/task force-verifier:local python3 -c "import sys; sys.path.insert(0, \"/task/tests\"); import generate_data as G; [G.write(n, G.simulate(n, G.SPECS[n][\"seed\"]), \"/task/environment/data/\" + n) for n in G.DEV]" && echo DEV_OK
