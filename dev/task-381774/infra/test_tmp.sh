#!/bin/bash
# Mechanics test of final_validation.sh modes O and B on the STAGED copy (trivial estimator, truth-based answers).
I=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-381774/infra
export TASK=$I/stage/task EV=$I/evlogs VIMG=unrec381774-verifier:tmp AIMG=unrec381774-agent:tmp W=$HOME/unrec381774-infra
mkdir -p $EV
bash $TASK/solution/evidence/final_validation.sh O > $EV/modeO.out 2>&1; echo "mode O exit $?" >> $EV/modeO.out
bash $TASK/solution/evidence/final_validation.sh B > $EV/modeB.out 2>&1; echo "mode B exit $?" >> $EV/modeB.out
echo ALLDONE >> $EV/modeB.out
