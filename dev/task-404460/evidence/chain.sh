#!/bin/bash
# wait for the running queue (its log gets a DONE line), then run the given queue files one after another
cd "$(dirname "$0")/.."
while ! grep -q DONE evidence/val.log 2>/dev/null; do sleep 20; done
for q in "$@"; do bash evidence/run_queue.sh "$q" 4 >> evidence/chain.log 2>&1; done
echo CHAIN DONE
