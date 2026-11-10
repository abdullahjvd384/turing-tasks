#!/bin/bash
# waits for streams A and R, then stream B (controls, alternatives live, fault probes, read-only probe, regeneration)
EV=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
until grep -q "STREAM A DONE" $EV/streamA.out && grep -q "RUNS 4 5 DONE" $EV/streamR.out; do sleep 30; done
bash $EV/final_validation.sh B
