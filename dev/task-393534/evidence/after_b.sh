#!/bin/bash
cd "$(dirname "$0")/.."
until [ -f evidence/b.log ] && [ $(wc -l < evidence/b.log) -ge 8 ]; do sleep 20; done
../../.venv/Scripts/python.exe evidence/run_queue.py evidence/jobs_edge.txt evidence/edge.jsonl 3 > evidence/edge.log 2>&1
echo "edge done"
