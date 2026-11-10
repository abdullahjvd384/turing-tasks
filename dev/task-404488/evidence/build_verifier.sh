#!/bin/bash
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
cd /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-404488
docker build -q -t pair-verifier:local tests && echo VERIFIER_OK
docker run --rm --network none pair-verifier:local bash -c 'cd /tests && python3 -c "import ast,sys; ast.parse(open(\"test_state.py\").read()); print(\"syntax ok\")"; ls -la /tests /tests/data | head -20'
