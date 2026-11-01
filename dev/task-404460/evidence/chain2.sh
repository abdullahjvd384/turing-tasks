#!/bin/bash
# wait for chain.sh (its log gets CHAIN DONE), then run the given queue files one after another with retries
cd "$(dirname "$0")/.."
while ! grep -q "DONE evidence/jobs_alt_k1.txt" evidence/chain.log 2>/dev/null; do sleep 20; done
for q in "$@"; do bash evidence/run_q.sh "$q" 4 >> evidence/chain2.log 2>&1; done
echo CHAIN2 DONE
