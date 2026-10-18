# Run records (#392762, production-line-stop-cascades), hardened design (2026-10-18)

The design was hardened like its sibling #392739 after a frontier model solved that task with a pooled
nonparametric smoother of the shared level: shorter regimes with large jumps (log-sd 1.1, mean dwell
4.7-8.5 min), follow-on delays c 3-30 s, lower fresh-stop rates. Verifier as uploaded (TOL_K = 0.50,
TOL_R = 0.10). Machine: Docker Desktop in WSL2 (4 CPUs), shared with other jobs.

- **Calibration** (3 replicates x 6 hidden sets; `calibration_table.txt`, raw fitted matrices in
  `calibration_runs.jsonl`): tolerance rule 1.25 x the worst error of the three correct estimators
  (reference, coarser HMM, independent MMPP comparator) over 54 fits, rounded up (0.3692 -> 0.50;
  0.0786 -> 0.10). Reference, coarser HMM, MMPP: 18/18, 3/3 joint. Shared AR(1) level (no jumps): 15/18,
  1/3 joint. Smoother sigma = 1 and 1.5 min: 0/18 each (smallest cascade-size error 0.655). Per-station
  HMM level: 0/18.
- **Controls on the verifier as uploaded** (`control_results.json`): reference 1 (0 of 20 failed);
  independent MMPP comparator 1 (0 of 20 failed); isolation probes 1; smoother sigma = 1 min 0 (every
  accuracy check failed); empty, no causation, constant rate, fixed answer, string values, crash,
  network-dependent, read-truth, symlink, write-reward, reward-daemon 0; no `reward.json` left.
- **Offline oracle check**: agent image builds, no leaks, `solve.sh` with `--network none`: exit 0.
- **Regeneration**: all 18 hidden files and `ground_truth.json` byte for byte in the verifier image
  (sha256 `37a9ab2977f2...b6f44cd44`).
- **Isolation / network block**: passed on this verifier code (unchanged since their runs).
- **Identifiability** (`identifiability.py --fast`, 65 shifts of the scored quantities by the tolerances):
  min KL 0.2 nats, median 2.0, none exact.
