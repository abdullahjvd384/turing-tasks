#!/bin/bash
cd "$(dirname "$0")"
until grep -q "controls b done" logs/controls_b_driver.log 2>/dev/null; do sleep 20; done
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393492/evidence/controls_a.sh > logs/controls_a_driver.log 2>&1
echo chained-a-finished
