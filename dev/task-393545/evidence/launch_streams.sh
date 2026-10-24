#!/bin/bash
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/evidence
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 5; done
docker build -q -t panel-verifier:local /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545/tests && echo BUILD_OK
nohup bash "$EV/stream_a.sh" > "$EV/logs/stream_a.out" 2>&1 &
nohup bash "$EV/stream_b.sh" > "$EV/logs/stream_b.out" 2>&1 &
sleep 5; ps -eo cmd | grep -c '[r]un_controls'
