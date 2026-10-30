#!/bin/bash
cd "$(dirname "$0")/.."
until [ $(wc -l < evidence/val.log) -ge 30 ]; do sleep 20; done
../../.venv/Scripts/python.exe evidence/run_queue.py evidence/jobs_b.txt evidence/b.jsonl 1 > evidence/b.log 2>&1
echo "queue b done"
