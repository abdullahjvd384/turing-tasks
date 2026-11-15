#!/bin/bash
cd "$(dirname "$0")"
while [ $(grep -c "" jobs_ctl.txt.log 2>/dev/null) -lt 72 ]; do sleep 30; done
../../.venv/Scripts/python.exe run_queue.py jobs_extra.txt 11 > extra_queue.log 2>&1
