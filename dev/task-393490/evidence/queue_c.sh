#!/bin/bash
# after the light controls: the comparator through the verifier
cd "$(dirname "$0")"
until grep -q "km_deconv " logs/ctl_light.log; do sleep 20; done
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393490/evidence/ctl_heavy_a.sh > logs/ctl_heavy_a.log 2>&1
