# Project log — TB-Science task #392708 (`spike-train-coupling-inference`)

Turing eval platform, project "Terminal Bench Science". Built with Claude Code on 2026-10-17 at
the author's request: "highly similar to #381730, keep the method, move it to a different domain
in which the same patterns occur". #381730 (Hawkes order flow, hidden persistent activity level)
passed every review and both pass5 models failed on it. **No blind agent trials** (author's
decision: AI credit limit and time).

Metadata (author's choice after the PM mapping of 2026-10-16): `life-sciences` / `neuroscience` /
`spike-train analysis`; schema 1.4 new structure (`turing/spike-train-coupling-inference`).

## 1. The mapping (same mathematics, neuroscience data)

Every number of #381730 is kept and the time unit is read as milliseconds instead of seconds. A
time rescaling leaves branching ratios, spectral radius and endogenous fractions unchanged, so
the statistical problem, the oracle and the verifier carry over exactly.

| #381730 (order flow) | #392708 (spike trains) |
|---|---|
| 3 instruments | 3 multi-unit recording channels |
| 20 trading sessions of 23,400 s | 20 trials of 23,400 ms (23.4 s), 63 s inter-trial interval |
| truncated Lomax reaction kernel, 600 s, c 1–10 s | spike-evoked delay kernel, 600 ms, c 1–10 ms (synaptic delays) |
| time-of-day shape | stimulus-locked rate profile (PSTH), the same every trial |
| activity level: Markov regimes, dwell 7–20 min | excitability level: persistent states, dwell 0.42–1.2 s (up/down-like) |
| recording outages | artifact windows (saturation, movement) |
| background rates 0.005–0.02 /s | 5–20 Hz |
| `events.csv` (time, instrument), `sessions.csv` (session, open, close), `outages.csv` | `spikes.csv` (time, channel), `trials.csv` (trial, start, end), `artifacts.csv` (start, end) |

New parameter sets and seeds (dev 41–43, hidden 501–506), same ranges and structure as #381730
(including an isolated channel in hidden 3 and a cyclic network in hidden 6), so no dataset repeats.

## 2. Files

- `tasks/task-392708/`: upload contents. `tests/generate_data.py` is the master generator;
  `tests/test_state.py` is #381730's final verifier (isolation, purge, seccomp no-network filter,
  `test_graded_offline`) with the new file names and the workdir prefix `spikes_`.
- `solution/estimate.py`: #381730's reference with the new file and column names only.
- `dev/task-392708/evidence/`: #381730's controls, calibration, isolation, network-probe,
  identifiability and ship scripts, ported (names, image `spike-verifier:local`, carry files
  `/tmp/spikes_carry`, saboteur glob `/tmp/spikes_*`).

## 3. instruction.md (derived from the author's #381730 text; DISCLOSE)

The instruction is the author's final #381730 instruction (which passed every auto-review check)
with **domain-term and unit substitutions only**, sentence structure unchanged (script:
23 exact substitutions, asserted; no "instrument / session / order-flow / trading / outage /
event" left). Changed terms: order-flow events → spikes; instrument → channel; trading session →
trial; overnight gap → inter-trial interval; time-of-day shape → stimulus-locked rate profile;
activity level → excitability level; recording outage → artifact window; seconds → milliseconds
(kernel, delays, correlation lag, time column; "about an hour" → "about 3.6 seconds"); file and
column names; "millisecond resolution" → "microsecond resolution"; event counts "18,000 and
34,000" → "17,500 and 34,500". The author may rewrite any sentence in their own words (facts in
`instruction-facts-checklist.md`).

## 4. Measured facts behind the instruction

- Recorded spikes: hidden 17,585–34,201 (hidden_2 smallest, hidden_4 largest); dev 18,260–22,858;
  largest hidden / largest dev = 1.50.
- Stimulus profile: largest change within the first or last 3.6 s over all nine datasets 1.89×
  ("up to about a factor of 2"); whole trial 9.4×.
- Kernel ranges over all nine datasets: c 1–10 ms, γ 0.4–0.9. Smallest mean dwell 420 ms, so
  corr(level(t), level(t+u)) = exp(−u/dwell) ≥ 1 − u/420.
- `sha256(tests/data/ground_truth.json)` = `df5567ea827b…9056ad8b` (identical when regenerated
  in the verifier image, numpy 1.26.4).

## 5. Verification log

See `dev/task-392708/evidence/runs.md` and the README Verification section.

## 6. Results (2026-10-17)

- **Calibration** (4 replicates × 6 hidden sets): reference worst 0.058 / 0.058 / 0.083 (A / |ρ| / f),
  100% of sets and 4/4 joint; `hmm_coarse` and `lgcp_ar1` (positive variants) 100%, 4/4; iid 900-ms
  bins 21% of sets, 0/4 joint (median Δρ +0.09); free 900-ms levels 33%, 0/4 (median Δρ −0.08); one
  level per trial 0%, 0/4 (+0.20). Table: `dev/task-392708/evidence/calibration_table.md`.
- **Controls** (18, verifier as uploaded): all as expected, no `reward.json` left. Not run (time):
  `extra_key`, `string_numbers`, `blocks_re5`, `shared_profile`.
- **Isolation / network / offline / regeneration**: all PASS (`runs.md`). Harbor nop 0, no exception.
- **Identifiability** (stated restrictions, fast mode, 79 shifts): closest alternative 0.7 nats,
  median 14.1, none exact.
- `tools/make_upload.py --check 392708`: OK; zip built. Open risk: pass5 (no blind trials, author's
  decision); the method is the one that broke both models on #381730.

## 7. pass5RewardValidation run #93940 (2026-10-17 18:37): invalid Opus rollout — PLATFORM issue

- GPT: valid rollout, reward 0 (broken, as intended).
- claude-opus-5-5 [low]: "invalid rollout, so that model is not proven broken … rerun the evaluation
  for that model". Pass@1 harbor_trial_2 (Opus, 17:09–18:15): reward "—". Warning: "trial
  6790957_27422460__task__LdazK6Y has an unclassified invalidity reason: DaytonaAuthorizationError:
  Failed to create sandbox: Organization is suspended: Depleted credits."
- Root cause: the platform's sandbox provider (Daytona) refused to create the container because the
  platform organization's credits were depleted. No task code ran; GPT ran the same task fine; oracle,
  cheat and auto review passed. **Not a task defect: do not modify or re-upload.**
- Action: re-run the evaluation for claude-opus-5-5 once credits are restored (Pass@1 shows 5 of 6
  attempts remaining); if it repeats, report the Daytona error to the PM/support.
