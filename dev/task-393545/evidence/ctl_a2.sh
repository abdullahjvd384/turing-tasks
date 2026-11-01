#!/bin/bash
# list | stop: containers and processes of stream A2 (verifier runs mounting det_* directories)
for c in $(docker ps -q); do
  m=$(docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' "$c")
  echo "$c $m"
  if [ "$1" = stop ] && echo "$m" | grep -q "/det_"; then docker rm -f "$c" > /dev/null && echo "  removed $c"; fi
done
if [ "$1" = stop ]; then
  for p in $(pgrep -f "final_validation.sh A2"); do kill "$p" 2>/dev/null && echo "  killed $p"; done
fi
