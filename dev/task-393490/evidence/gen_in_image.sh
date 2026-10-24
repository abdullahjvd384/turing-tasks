#!/bin/bash
set -eu
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490
docker run --rm -e PYTHONDONTWRITEBYTECODE=1 -v "$TASK":/task force-verifier:local python3 /task/tests/generate_data.py /task && echo GEN_OK
