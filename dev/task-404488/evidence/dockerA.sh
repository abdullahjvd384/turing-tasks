#!/bin/bash
# stream A: rebuild both images, offline oracle, verifier runs 1-3
EV=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
bash $EV/final_validation.sh build > /tmp/pair_build.log 2>&1 || { echo BUILD FAILED; exit 1; }
bash $EV/final_validation.sh A
