#!/bin/bash
# Stop ONLY this task's control lane: its run_controls.py process (by PID) and its incubation-verifier containers.
for p in $(pgrep -f "run_controls.py /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-382876"); do
  echo "kill pid $p"; kill "$p"
done
for c in $(docker ps -q --filter ancestor=incubation-verifier:local); do
  echo "remove container $c"; docker rm -f "$c" > /dev/null
done
sleep 2
echo "remaining 382876 processes:"; pgrep -af "tasks/task-382876" || echo "none"
docker ps --format "{{.ID}} {{.Image}}" | grep incubation || echo "no incubation containers"
