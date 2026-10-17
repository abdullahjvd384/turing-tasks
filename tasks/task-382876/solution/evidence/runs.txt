# Run records (final design, 2026-10-12)

Local Docker (Docker Desktop 29.8, WSL2 Ubuntu 24.04, harbor 0.24.0). The task folder was copied to
a scratch directory with a stand-in `instruction.md` (the facts brief), because the author writes
the instruction; nothing else differs from the upload.

## Harbor oracle x5 (`harbor run -p <task> -a oracle -k 5 -n 1`, job 2026-10-12__05-44-20, after the contract-before-correctness fix)

| Trial | Reward | Agent (solve.sh) | Verifier (6 hidden line lists) |
|---|---|---|---|
| ETzZ6kJ | 1.0 | 19 s | 157 s |
| NZCRBuX | 1.0 | 15 s | 145 s |
| TFhSNeg | 1.0 | 18 s | 137 s |
| iZaZsLP | 1.0 | 15 s | 143 s |
| mysRsid | 1.0 | 19 s | 136 s |

5/5 trials, mean reward 1.000, no exceptions; total job time 15 min 54 s.

## Harbor nop (`harbor run -p <task> -a nop`, job 2026-10-12__06-00-25)

Reward 0.0 (1 trial, no exceptions, 56 s); only `reward.txt` written.

Harbor's preflight runs a bare `docker info` with a 10 s timeout; on this host `docker info` takes
23–28 s because it probes 15 Docker Desktop CLI plugins. The run script answered that one preflight
call with a ping of the Docker daemon socket; every other Docker command was the real CLI.

## Reference on the hidden line lists (direct run)

| Line list | Cases | Structure chosen by BIC | Median error | q95 error |
|---|---|---|---|---|
| hidden_1 | 12,000 | arrival + departure day | −0.015 | −0.015 |
| hidden_2 | 12,000 | arrival + departure day | +0.097 | +0.030 |
| hidden_3 | 10,000 | arrival + departure day | +0.040 | +0.053 |
| hidden_4 | 12,000 | arrival + departure day | +0.034 | +0.078 |
| hidden_5 | 10,000 | arrival + departure day | −0.025 | −0.050 |
| hidden_6 | 10,000 | none | −0.128 | −0.012 |

## Controls (real verifier image, 2 CPUs, 4 GB, no network, Harbor reward precedence)

All 23 controls as expected after the contract-before-correctness fix (`control_results.json`; `extra_key` now fails 18/19 checks): reference, coarser-sieve and histogram
variants and the isolation probe reward 1 (0/19 failed); every mistake and exploit reward 0; no
`reward.json` left by either reward exploit.

## Generator reproduction

`python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy 1.26.4, scipy 1.13.1)
reproduces all six hidden line lists (`hidden_cases.csv`, `hidden_study.json`) and
`ground_truth.json` byte for byte; sha256 of `ground_truth.json`:
`48709c16994bc096a3c6c20e75cf3ee348c90663a8f1ce32d7239dd59382a135`.

## Offline oracle run

The agent image (`environment/`) builds; `/root` holds only `data/` (outbreak_1–3) and an empty
`estimator/`; a file-system search finds no `ground_truth.json`, `hidden_cases.csv` or `solve.sh`.
`solve.sh` with `--network none` installs the reference and runs it on the three development line
lists in 23 s, exit 0.

## 2026-10-17 (after post-eval review and L2 review #459298: final verifier and instruction)

- Harbor oracle ×5: reward 1.0 in 5 of 5 trials, 0 exceptions (job 2026-10-17__08-25-22).
- Harbor nop: reward 0.0 (job 2026-10-17__08-58-40).
- Generator reproduction inside the verifier image: all 12 hidden files and `ground_truth.json` identical
  (sha256 48709c16994bc096a3c6c20e75cf3ee348c90663a8f1ce32d7239dd59382a135); numpy 1.26.4, scipy 1.13.1.
- Controls: 25/25 as expected (control_results.json), including state_carry (1) and crash_after_output (0).
