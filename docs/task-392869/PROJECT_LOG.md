# Project log — TB-Science task #392869 (`live-stream-engagement-cascades`)

Built with Claude Code on 2026-10-19 at the author's request: "highly similar to #381730, moved to a
different mathematics category with the same patterns, made as hard and advanced as possible so both
models fail; no trials (credit limit and time); every AR check (qualityChecks, pass5RewardValidation)
must pass". **No blind agent trials** (author's decision).

Metadata: `mathematical-sciences` / `applied-mathematics` / `stochastic point processes: engagement
cascade modelling`; schema 1.4 new structure (`turing/live-stream-engagement-cascades`).

## 1. Design

Base: the hardened "D3" design of #392739 / #392762 (#381730's hidden persistent level, made shared by
the three types as in #390027, then hardened after GPT-6 solved #392739 v1 with a pooled smoother:
regimes 4.7-8.5 min with log-sd 1.1 jumps, delays c 3-27 s, half the background rates). GPT-6's own
smoother fails that design at every width.

**New crux (the "harder, more advanced" layer): coarsened timestamps.** Tips (type 2) are recorded
rounded down to the whole minute; chat messages and reactions to the millisecond. The true tip times
are latent. Prototype on the hidden parameter sets, with the level modelled correctly
(`.calib_tmp/t392869/`, the reference of #392739 run on each variant of the same data):

| handling of tip times | result |
|---|---|
| true times (unattainable) | all 6 pass (worst 0.056 / 0.060 / 0.053) |
| recorded or mid-minute times as exact | all 6 fail (A[2][2] up to +0.42: same-minute ties) |
| uniform jitter on the minute, never revised | fails hidden_1 (f_2 -0.137) and hidden_6 (A[0][2] -0.153) |
| latent times imputed (stochastic EM, the reference) | all 6 pass (worst 0.067 / 0.046 / 0.061) |

Jitter keeps the tip-tip mass (the EM reorders same-minute pairs) but loses the order of tips relative
to the exact chat/reaction events, so the cross entries and f_2 are biased.

Domain mapping: 3 engagement types of one live channel (chat messages, reactions, tips), 20 daily
broadcasts 09:30-16:00, shared audience level (raids, referrals, features), event-log outages (whole
minutes), tips from an external payment service with minute timestamps.

## 2. Files

- `tasks/task-392869/tests/generate_data.py`: master generator (seeds 911-913 dev, 901-906 hidden);
  outages on whole minutes; tips floored to the minute in the written files.
- `tests/test_state.py`: #392871's verifier infrastructure (isolation, purge, seccomp no-network,
  package allowlist guard, duplicate-key rejection) + #392739's scoring, with one complete `_contract`
  called by every accuracy test.
- `solution/estimate.py`: #392739's shared-level HMM EM + Metropolis-within-Gibbs imputation of the tip
  times (uniform proposal on the minute, full Hawkes conditional given a level path drawn by FFBS),
  stochastic EM (30 plain EM, 30 burn-in, 40 averaged iterations); kernel parameters bounded to the
  stated ranges.
- `solution/evidence/mmpp_comparator.py`: structurally independent comparator (finite-state MMPP level,
  14 free levels, learned jump distribution) with the same latent-time move.
- `dev/task-392869/evidence/`: controls, run_controls, calibrate, smoother_core (GPT-6's program).

## 3. instruction.md (DISCLOSE in the AI-assistance statement)

Derived from the author's #392739 instruction with domain-term substitutions (contacts -> engagement
events, channel -> type, operating day -> broadcast, demand level -> audience level, contact-log
outages -> event-log outages, file and column names). New or changed sentences written by Claude
(minimal, factual; the author may reword them, facts in `instruction-facts-checklist.md`):
1. the type labels and the tip-time recording sentence ("Chat messages and reactions are recorded to
   millisecond resolution. Tips are confirmed by an external payment service that keeps only the minute:
   a tip that occurred at time $ t $ is recorded at $ 60 \lfloor t / 60 \rfloor $.") and "Broadcasts
   and outages start and end on whole minutes.";
2. "The data follows a three-type linear Hawkes process in the true event times.";
3. the profile bound, hedge-free: "within any one-hour period, its largest value is at most 2.4 times
   its smallest" (replaces "no features shorter than about an hour ... about a factor of two");
4. "tip-time recording" in the held-out structure sentence; event counts "between 7,500 and 14,000 ...
   at most 1.2 times";
5. the package sentence in #392871's wording ("Use only Python 3.11's standard library and ...");
6. the tolerance values.

## 4. Measured facts

- Recorded events: hidden 7,653-13,584; dev 8,830-11,728; largest hidden / largest dev = 1.158.
- Profile: largest ratio within any one-hour window 2.33 (first/last hour 1.89); whole broadcast 9.45.
- Kernel: c 3-16.5 s, gamma 0.4-0.75 (stated 3-30, 0.4-0.9). Level: CV 1.534 (bound 1.6), one-minute
  correlation >= exp(-60/280) = 0.807 (bound 0.8).

## 5. Results

See `dev/task-392869/evidence/runs.md` and the README Verification section.

## 6. Results (2026-10-19)

- **Hardening round:** in the first spec set the jitter control passed all six sets in 1 of 4 calibration
  replicates. The tip cross-links of hidden_1, 2, 4, 5, 6 were strengthened (sharper triggering kernels,
  larger message->tip / reaction->tip entries); old rows in `dev/.../logs/superseded/`.
- **Calibration** (3 reps x 6 hidden sets): reference 18/18, 3/3 joint (0.070 / 0.079 / 0.098); MMPP
  comparator 18/18, 3/3; jitter 0/3 joint (fails hidden_1 and hidden_6 every replicate); GPT-6 smoother
  0/36. Tolerances by rule (smallest 0.01 >= 1.25 x worst correct error): 0.11 / 0.10 / 0.13.
- **Controls** (25, real verifier): all as expected; reference and comparator 1 (0/27 failed); every
  crux control and exploit 0; isolation probes 1; no reward.json. First reference/comparator runs were
  killed by a Docker restart (another session shared Docker), re-graded alone. `symlink_truth` run from
  WSL (Windows cannot create the symlink).
- Exit-path isolation ALL PASS; regeneration byte-identical in the verifier image; offline oracle check
  passed. `make_upload.py --check 392869` OK; `uploads/task-392869.zip` built (46 files, 0.45 MB).
- Not run (author's decision: credits/time): blind agent trials, Harbor oracle/nop. Open risk: pass5.

## 7. Task Data Validation AR (2026-10-19, score 4.6): tests Coverage FAIL, fixed

Finding: the instruction promises that creating any non-local socket fails with a permission error, but
`test_graded_offline` accepted probe status 1 (socket created, nothing answered). Fix: NET_PROBE now checks
every stated rule (IPv4 TCP/UDP, IPv6 TCP/UDP, packet sockets refused with a permission error; AF_UNIX
still works; io_uring_setup refused with a permission error; nothing reachable) and the test accepts exit
status 0 only. Verified in the verifier image with no network and WITH internet (pypi.org 200): test
passes. Data, solution, tolerances unchanged. make_upload refuses `offline in (0, 1)`. Every other task's
test_state.py has the same line (to port before its re-upload). Zip rebuilt.
