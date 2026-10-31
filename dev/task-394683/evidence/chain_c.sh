#!/bin/bash
# start queue c (science controls) when the main queue has written all its results
cd "$(dirname "$0")/.."
until [ $(wc -l < evidence/main.log) -ge $(grep -c . evidence/jobs_main.txt) ]; do sleep 20; done
../../.venv/Scripts/python.exe evidence/run_queue.py evidence/jobs_c.txt evidence/c.jsonl 3 > evidence/c.log 2>&1
