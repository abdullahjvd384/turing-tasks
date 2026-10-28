#!/bin/bash
# Start job list A as soon as the comparator calibration has written all 15 records (frees its CPU slot).
cd "$(dirname "$0")"
until [ "$(wc -l < calib_comparator.jsonl)" -ge 15 ]; do sleep 20; done
echo "comparator calibration complete $(date +%T); starting jobs_a"
bash run_jobs.sh dev/task-392739/evidence/jobs_a.txt
