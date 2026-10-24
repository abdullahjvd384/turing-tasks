#!/bin/bash
for p in $(pgrep -f run_controls.py); do kill -9 $p; done
for c in $(docker ps -q); do docker kill $c >/dev/null; done
sleep 2
echo containers $(docker ps -q | wc -l) runners $(pgrep -f run_controls.py | wc -l)
