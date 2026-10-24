#!/bin/bash
for p in $(pgrep -f "stream_[ab].sh") $(pgrep -f "run_control[s].py"); do kill $p 2>/dev/null; done
sleep 1
docker ps -q | xargs -r docker kill
docker ps --format '{{.ID}} {{.Status}}'
echo cleaned
