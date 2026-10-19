#!/bin/bash
# usage (WSL): bash kill_lane.sh <runner pid> <control name>  - stop a control lane's runner and the container
# currently grading <control name> for it
kill "$1" 2>/dev/null && echo "killed runner $1"
for c in $(docker ps -q); do
  m=$(docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' "$c")
  case "$m" in *"/$2 "*|*"/$2"*) docker kill "$c" > /dev/null && echo "killed container $c ($2)";; esac
done
docker ps --format '{{.ID}} {{.Status}}'
