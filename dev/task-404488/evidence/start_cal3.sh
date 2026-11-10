#!/bin/bash
cd "$(dirname "$0")"
until grep -q ALLDONE cal2.jsonl.log 2>/dev/null; do sleep 20; done
bash runq.sh jobs_cal3.txt cal2.jsonl 4
