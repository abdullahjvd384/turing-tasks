#!/bin/bash
cd "$(dirname "$0")"
until grep -q ALLDONE ../proto/q15.out 2>/dev/null; do sleep 20; done
bash runq.sh jobs_all.txt main.jsonl 4
