# Project log — TB-Science task #393413 (`trading-system-alert-cascades`)

Built with Claude Code on 2026-10-20 at the author's request: "highly similar to #381730, moved to a
different mathematics domain (applied-mathematics, formal-mathematics, operations-research, statistics)
with the same patterns, made as hard and advanced as possible so both models fail; no trials (AI credit
limit and time); every AR check (qualityChecks, pass5RewardValidation) must pass". **No blind agent
trials** (author's decision).

Metadata: `mathematical-sciences` / `applied-mathematics` / `stochastic point processes: alert-cascade
inference with latent event times and missing event types`; schema 1.4 new structure
(`turing/trading-system-alert-cascades`).

## 1. Design

Base: #393406 (the latest #381730 port: #381730's hidden persistent level, shared by three types as in
#390027, hardened as in #392739 D3 after GPT-6 solved #392739 v1 with a pooled smoother; plus polled,
interval-censored timestamps for two of the three types).

**The harder layer: missing marks (lost alert codes) on top of the polling.**
- Types 1 (order-gateway) and 2 (market-data feed) share ONE irregular poll schedule (gaps uniform on
  15–75 s, `polls.csv` with a single `time` column), so their relative order inside an interval is
  fully latent.
- Each polled alert independently loses its code with probability q (same for both types, fixed per
  dataset, NOT stated; data 0.35–0.50, i.e. 35–50 % of the polled alerts) and is recorded with type −1.
  The true type is a second latent variable, entangled with the latent time.
- Ground-truth endogenous fraction of type i: realised share of triggered alerts among the recorded
  alerts whose TRUE type is i (mapped or not).
- Reference: #393406's stochastic EM; the Metropolis-within-Gibbs move proposes a uniform time on the
  interval and, for an unmapped alert, a type flip with probability 1/2 (symmetric); q cancels in the
  ratio. f_i = 1 − Σ background responsibilities of type i / Σ count of type i, both averaged over the
  last 40 iterations.

Prototype 1 (q 0.25–0.40, `dev/.../logs/proto_r0.*`): reference passed 5/6; hidden_2 (A01 = 0.30
gateway→breach AND A20 = 0.30 breach→feed, "mirrored") failed by A10 0.115: an unmapped alert in the same
interval as a breach is either a gateway alert before it or a feed alert after it. Drop-unmapped passed
3/6 with thin margins (q too low). Fix (change the data, never the tolerance): hidden_2 redesigned
(A = [[.24,.10,0],[.32,.30,.06],[.10,.08,.34]]), q raised to 0.35–0.50.

Prototype 2 (shipped seeds, `logs/proto_r1.*`): reference 6/6 (worst 0.088 / 0.051 / 0.101);
fixed random labels fail 5/6 (0.107–0.165; hidden_6 symmetric passes); drop-unmapped fails 5/6
(0.101–0.173; passes hidden_2 where the reference overestimates A10); jitter fails 5/6 (0.112–0.235).

Calibration v1 (gaps 30–150 s; `logs/calibration_runs_v1_poll30_150.jsonl`, `calibration_table_v1_...`):
- the first hidden_6 (all four breach↔polled links strong, A02 .26 / A20 .30) gave a systematic breach↔feed
  direction misallocation (+0.05..+0.11 on A02 in 3/3 replicates) → redesigned to a two-way link with the
  gateway type only: A = [[.20,.28,.06],[.32,.08,0],[.06,.04,.34]] (12,275 alerts);
- correct estimators' worst 0.099 / 0.066 / 0.123 → rule tolerances 0.13 / 0.09 / 0.16, and at those the
  fixed-random-labels control PASSED all six sets in 1/3 replicates (crux-survives-baselines violated).
  Root cause: the reference's error came from breach↔polled order ambiguity inside long intervals, which
  inflated the tolerance.
- Variant (`logs/variants.jsonl`, tag poll15_75, rep 0): gaps 15–75 s → reference worst 0.051 / 0.068 /
  0.111 (A error halved); fixed labels 0.063–0.139, jitter 0.033–0.110 (f up to 0.119), drop 0.090–0.138.
  **Adopted gaps 15–75 s** for every dataset (v2). The data change only in the poll schedule and code-loss
  draws (event simulation unchanged; counts identical).

Domain mapping: an exchange's trading system; 20 trading sessions 09:30–16:00; shared market-activity
level (news, auctions); alert-log outages (whole minutes); the central monitoring system polls the
trading system's monitoring agent, which reports gateway and feed alerts; unmapped alert codes.

## 2. Files

- `tasks/task-393413/tests/generate_data.py`: generator (seeds 941–943 dev, 951–956 hidden).
- `tests/test_state.py`: #393406's verifier (file names `alerts.csv`, `sessions.csv`, `outages.csv`,
  `polls.csv`; tempdir prefix `tsalert_`).
- `solution/estimate.py`: reference; `labels=` (drop, drop_rescale, fixed) and `times=` (jitter, redraw,
  poll, mid) switches for the crux controls (time controls still impute the types).
- `solution/evidence/mmpp_comparator.py`: finite-state MMPP comparator with the same latent time/type move.
- `dev/task-393413/evidence/`: proto.py, variant.py, calibrate.py, controls.py, run_controls.py,
  smoother_core.py (GPT-6's program; unmapped alerts dropped), oracle_answers.py, isolation_check.py.

## 3. instruction.md (DISCLOSE in the AI-assistance statement)

Derived from the author's #393406 instruction with domain-term substitutions (faults → alerts, hub →
exchange trading system, shift → session, parcel-flow level → market-activity level, file and column
names, type labels). New or changed sentences written by Claude (minimal, factual; the author may reword
them, facts in `instruction-facts-checklist.md`):
1. type label −1 in the `alerts.csv` sentence;
2. the polling sentence, now one schedule: "Order-gateway and market-data feed alerts are logged only when
   the central monitoring system polls the trading system's monitoring agent: such an alert that occurred
   at time $ t $ is recorded at the first poll time that is later than $ t $.";
3. the code-loss sentence: "Each of these alerts loses its alert code independently of everything else,
   with a probability that is the same for types 1 and 2 and the same throughout a dataset; its value is
   not given.";
4. `polls.csv` "lists every poll time in its column `time`", gap bound 75 s, "is a poll time";
5. "in the true alert times and types"; the endogenous-fraction clause "including those recorded with
   label -1 whose true type it is";
6. "polling and code loss of types 1 and 2"; counts "between 7,800 and 12,300 recorded alerts, at most
   1.18 times as many as the largest development dataset"; the tolerance values.

## 4. Measured facts

- Recorded alerts: hidden 7,877–12,275; dev 9,092–10,431; 12,275 / 10,431 = 1.177 (stated 1.18).
- Unmapped share of polled alerts: dev 0.353–0.488, hidden 0.398–0.496.
- Poll gaps within recorded windows ≤ 74.999 s (stated 75); every window boundary is a poll; no poll
  inside an outage (all 9 datasets).
- Profile: largest ratio within any one-hour window 2.33 (stated 2.4). Kernel c 3.5–14 s, γ 0.4–0.7.
  Level CV 1.534 (bound 1.6), one-minute correlation ≥ 0.807 (bound 0.8).
- Regeneration in the verifier image: byte-identical; sha256(ground_truth.json) = `e134bc7c109a…9fd4ebcd`.
- Exit-path isolation check: ALL PASS.

## 5. Results

Final design (v4): gaps 15–75 s, 20 sessions; hidden_1 A12 = 0, hidden_2 feed-centred
A = [[.24,0,.08],[.06,.30,.10],[.30,0,.26]] (a 30-session v3 was tried and dropped: its looser rule tolerances let
jitter and random labels pass all six sets in a replicate; records in `logs/*_v3_30sessions*`).
- Calibration (6 reps): reference 36/36, 6/6; MMPP 36/36, 6/6; jitter 0/6 joint, random labels 0/6, drop 0/6,
  smoother 0/72 sets. Tolerances by rule: **0.10 / 0.12 / 0.13**.
- Reference on shipped hidden sets: 0.078 / 0.067 / 0.118 (hidden_3 fraction is the thinnest margin).
- Controls (real verifier): all as expected; MMPP first failed hidden_5 by a hair with 40 averaged iterations
  (cross-platform Monte Carlo noise), passes with 80 (calibration rows used 40; disclosed in README).
- Harbor oracle 1.0, nop 0.0; isolation ALL PASS; regeneration byte-identical.
- `make_upload.py 393413`: OK, `uploads/task-393413.zip` (55 files, 0.85 MB).
- Not run (author's decision): blind agent trials. Open risk: pass5 unproven; platform-CPU Monte Carlo noise on the
  reference (thinnest margin hidden_3 f 0.118 vs 0.13).

## 6. Platform (2026-10-20)

All checks passed: qualityChecks (run #110424, AR #477927), oracle check, cheat trial, Pass@1 eval
(GPT / Opus / Qwen), pass5RewardValidation (run #111638, 1 non-blocking recommendation; AR #478677): both models
failed.
