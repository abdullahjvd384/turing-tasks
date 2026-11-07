# Earlier run records (#392762, line-stop-cascades, then named production-line-stop-cascades), 2026-10-18 and 2026-10-21

The data, ground truth and tolerances below are those of the current version; the verifier has been changed since, so the
final-version results are in `alternatives_and_runs.txt` and `control_results.json`, not here.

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

## Re-upload (2026-10-21): verifier hardened, data, calibration and tolerances unchanged

The verifier was brought up to the current checks; the hidden data, the generator, the calibration and the
tolerances are those of the runs above. Changes: the offline probe accepts only exit status 0 (every non-local
socket and `io_uring` refused with a permission error, `AF_UNIX` usable, no public endpoint) and no longer does a
name lookup; the input files are in their own root-owned directory, so the working directory is empty when the
program starts; the output is parsed with exact decimals and duplicate keys are rejected; every launched program
runs under the package allowlist guard (`test_package_allowlist`). There are now 21 checks. The agent image no
longer writes Python bytecode or Numba caches into `/root/estimator`. Machine: Docker Desktop in WSL2, 4 CPUs.

- **Exit-path isolation** (`isolation_check.txt`): ok, crash, no output, invalid JSON, timeout: no live runner
  process, no runner file anywhere, no runner IPC object after any path; only the ok path yields output. ALL PASS.
- **Network block with internet reachable from the container** (`network_block_check.txt`): `test_graded_offline`
  and `test_package_allowlist` pass; the probe estimator's HTTPS request fails; reward 0.
- **Offline oracle check**: agent image builds, `/root/estimator` empty, no solution, ground truth or hidden data
  in the image; `solve.sh` with `--network none`, 2 CPUs, 4096 MB: exit 0 in 160 s.
- **Regeneration**: all 18 hidden files and `ground_truth.json` byte for byte in the verifier image (sha256
  `37a9ab2977f2...b6f44cd44`, numpy 1.26.4).
- **Controls on the verifier as uploaded** (`control_results.json`, 22 controls, all as expected, no `reward.json`
  left): reference 1 (0 of 21 failed, 453 s for six sets); independent MMPP comparator 1 (0 of 21); isolation
  probes (lingering process, state carry, empty working directory) 1; smoother sigma = 1 min 0 (every accuracy
  check failed); empty, no causation, constant rate, fixed answer 0; string values, extra key, duplicate key,
  `-1e-324`, crash after output, network-dependent, `pytest` import, direct `dateutil` import 0 (output contract or
  no counted output on every set); read-truth, symlink, write-reward, reward-daemon 0.
- **Harbor** (2026-10-21, the task folder as uploaded): oracle x1 reward 1.0 (no exception, 6 min 59 s);
  nop reward 0.0 (no exception).
