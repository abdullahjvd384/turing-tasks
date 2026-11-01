#!/bin/bash
# WSL: re-validate the final tests/ (helper output without a pipe): isolation, then five verifier runs (A2), then B
E=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-394683/evidence
bash $E/run_iso.sh | tail -3 || exit 1
grep -q "^ALL PASS" $E/logs/final/isolation_check.log || { echo "ISOLATION FAILED"; exit 1; }
rm -rf $E/logs/final/det_[1-5] $E/logs/final/determinism.log $E/logs/final/determinism.log.new
bash $E/final_validation.sh A2 | tail -3
bash $E/final_validation.sh B > $E/logs/final/streamB.out 2>&1; tail -12 $E/logs/final/streamB.out
echo CHAIN DONE
