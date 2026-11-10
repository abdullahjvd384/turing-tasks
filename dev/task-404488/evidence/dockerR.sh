#!/bin/bash
# waits for the oracle artifact of stream A, then verifier runs 4 and 5
EV=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
until grep -q "offline oracle: exit 0" $EV/logs/final/offline_oracle.log 2>/dev/null; do sleep 20; done
bash $EV/final_validation.sh R 4 5
