#!/bin/bash
ps -eo pid,args | grep -E "final2.sh|final_validation.sh|run_controls.py" | grep -v grep
for p in $(ps -eo pid,args | grep -E "final2.sh|final_validation.sh|run_controls.py" | grep -v grep | awk '{print $1}'); do kill "$p" 2>/dev/null; done
sleep 2
docker ps --format '{{.ID}} {{.Image}} {{.Status}}'
for c in $(docker ps -q --filter ancestor=bpalarm-verifier:local); do docker kill "$c" > /dev/null; done
docker ps --format '{{.ID}} {{.Image}}' | grep bpalarm || echo "no bpalarm containers"
# clear the root-owned work directories as root
docker run --rm -v "$HOME/bpalarm-final:/w" -v "$HOME/bpalarm-controls:/c" bpalarm-verifier:local bash -c 'cd /w && ls; find /w -mindepth 1 -maxdepth 1 ! -name oracle_artifact ! -name oracle_src -exec rm -rf {} +; rm -rf /c/*; ls /w'
