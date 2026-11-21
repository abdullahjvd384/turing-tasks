#!/bin/bash
# Copy the shipped subset of the final validation (run_final.sh outputs, dev/task-381775/evidence) into
# tasks/task-381775/solution/evidence: the summary (validation.txt = compare_runs.py output + probes.txt), the control
# and alternative results, and for the two live alternatives and the oracle's run_1 their diagnostics.json and
# run_times.json (per-dataset outputs, errors and seconds). Raw pytest output stays in dev/.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
EVS=$(cd "$HERE/../../../tasks/task-381775/solution/evidence" && pwd)
{ echo "Summary of the final validation. The raw logs it names (offline_oracle.txt, probes.txt, determinism/run_1..5,"
  echo "the probe scripts) stay in the author's repository; diagnostics.json and run_times.json of the oracle's run 1 and"
  echo "of every live alternative are in logs/. In the isolation check, 'zombies' are exited runner processes awaiting"
  echo "reaping by the check's own process (PID 1 of its container), not running ones; 'live runner processes' is 0."
  echo; cat "$HERE/final_validation.txt"; } > "$EVS/validation.txt"
{ echo; echo "== reward fault probes, read-only probe, regeneration, exit-path isolation (probes.txt)"; cat "$HERE/probes.txt"; } >> "$EVS/validation.txt"
cp "$HERE/control_results.json" "$HERE/alternatives_results.json" "$EVS/"
for n in independent ou_level fine_variant; do
    mkdir -p "$EVS/logs/$n"
    cp "$HERE/logs/$n/diagnostics.json" "$HERE/logs/$n/run_times.json" "$EVS/logs/$n/"
done
mkdir -p "$EVS/logs/oracle_run_1"
cp "$HERE/determinism/run_1/diagnostics.json" "$HERE/determinism/run_1/run_times.json" "$EVS/logs/oracle_run_1/"
echo "copied into $EVS"
