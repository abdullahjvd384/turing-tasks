#!/bin/bash
F=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-404488/evidence/final_validation.sh
bash $F build > /tmp/pair_build.log 2>&1 || { echo BUILD FAILED; exit 1; }
bash $F A
