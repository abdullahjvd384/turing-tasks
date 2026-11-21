#!/bin/bash
cd "$(dirname "$0")"
until grep -q "DOCK DONE" logs/q_gridcal.out 2>/dev/null; do sleep 30; done
bash dock.sh jobs_rest.txt 6 1 rest > logs/q_rest.out 2>&1
