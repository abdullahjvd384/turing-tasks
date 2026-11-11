#!/bin/bash
# Copy the shipped evidence into tasks/task-393445/solution/evidence (run from the repo root after the final runs).
set -e
E=dev/task-393445/evidence; S=tasks/task-393445/solution/evidence
rm -rf "$S"; mkdir -p "$S"
for f in README.txt calibration_table.txt edge_stress.txt edge_specs.py synthetic_plots.py synthetic_plots.txt \
         final_validation.txt offline_oracle.txt fault_probes.txt isolation_check.txt control_results.json \
         alternatives_results.json control_sem.py controls.py replay_answers.json oracle_answers.json \
         fixed_answer.json collect_answers.py evalv.py run_controls.py verifier_runs.py offline_oracle.py probes.py \
         probe_readonly.py compare_runs.py run_q.sh make_controls_table.py controls_table.txt make_control_sem.py; do
  cp "$E/$f" "$S/"
done
cp dev/task-393445/alt/comparator.py dev/task-393445/alt/exact_variant.py dev/task-393445/premise_table.txt \
   dev/task-393445/invariant_ledger.txt "$S"/
ls "$S" | wc -l
