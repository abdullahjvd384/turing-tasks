#!/bin/bash
cd "$(dirname "$0")/.."
until [ -f evidence/edge.log ] && [ $(wc -l < evidence/edge.log) -ge 4 ]; do sleep 20; done
../../.venv/Scripts/python.exe evidence/run_queue.py evidence/jobs_c.txt evidence/c.jsonl 3 > evidence/c.log 2>&1
echo "queue c done"
