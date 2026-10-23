#!/bin/bash
for pid in $(ps -eo pid,args | grep -E "controls_heavy_b.sh|control_results_heavy_b" | grep -v grep | awk '{print $1}'); do echo "kill $pid"; kill $pid; done
for c in $(docker ps -q); do if docker inspect $c | grep -q "smfret-controls-b"; then echo "stop $c"; docker stop -t 2 $c >/dev/null; fi; done
ps -eo pid,args | grep run_controls | grep -v grep
