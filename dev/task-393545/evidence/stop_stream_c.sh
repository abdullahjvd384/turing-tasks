#!/bin/bash
pid=$(pgrep -f "run_controls.py .* pooled frailty_naive nop" | head -1)
[ -n "$pid" ] && kill "$pid" && echo "stopped stream c ($pid)"
sleep 2
for c in $(docker ps -q); do
  m=$(docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' "$c")
  case "$m" in *"/nop "*) docker rm -f "$c" > /dev/null && echo "removed duplicate nop container";; esac
done
