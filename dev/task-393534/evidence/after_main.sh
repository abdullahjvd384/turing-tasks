#!/bin/bash
# start queue b when the main queue has written all 75 results
cd "$(dirname "$0")/.."
until [ $(wc -l < evidence/main.log) -ge 75 ]; do sleep 20; done
../../.venv/Scripts/python.exe evidence/run_queue.py evidence/jobs_b.txt evidence/b.jsonl 3 > evidence/b.log 2>&1
echo "queue b done"
