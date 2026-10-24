#!/bin/bash
cd "$(dirname "$0")"
until [ "$(wc -l < profile_scan.jsonl)" -ge 20 ]; do sleep 10; done
for s in s1 s2; do
  MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393490/evidence/ctl_$s.sh > logs/ctl_$s.log 2>&1 &
  sleep 3
done
wait
