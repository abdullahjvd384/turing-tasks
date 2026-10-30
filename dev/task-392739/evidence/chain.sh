#!/bin/bash
# after the validation queue: main queue, then calibration queue (2 workers each)
cd "C:/Users/abdul/OneDrive/Desktop/Turing-tasks"
while [ $(wc -l < dev/task-392739/evidence/val.jsonl 2>/dev/null || echo 0) -lt 18 ]; do sleep 20; done
export PYTHONDONTWRITEBYTECODE=1
.venv/Scripts/python.exe tasks/task-392739/solution/evidence/run_queue.py dev/task-392739/evidence/jobs_main.txt dev/task-392739/evidence/main.jsonl 2 > dev/task-392739/evidence/main.log 2>&1
.venv/Scripts/python.exe tasks/task-392739/solution/evidence/run_queue.py dev/task-392739/evidence/jobs_cal.txt dev/task-392739/evidence/cal.jsonl 2 > dev/task-392739/evidence/cal.log 2>&1
echo done > dev/task-392739/evidence/chain.done
