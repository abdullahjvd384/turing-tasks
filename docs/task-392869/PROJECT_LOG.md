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

## 8. L2 review, 2026-11-07: REJECTED, score 4.47 (tests - Structure 1, environment - Completeness 1) -> fixed (v1.1.0)

**Review.** `tests/test.sh` removed the reward before testing without writing a zero and left no reward for pytest statuses
other than 0/1; the CTRF report merged 27 parametrized cases into seven records; the slug `live-stream-engagement-cascades` has
four words. Also asked: a second defensible passing alternative beyond the oracle and the comparator, repeated verifier records
with identical grading intermediate values, and a README with referenced synthetic-data validation and an expert-time estimate.

**Root cause.** The copy under review was built 2026-10-19, before the protected-zero, CTRF, naming, limits and validation-package
rules (`--check` listed 18 refusals). Proactively also fixed what failed #392762's three Auto Reviews on the same data design:
the level's structure and law (one jump form, log-sd 1.1 in every set) and the profile family were constant across the hidden
sets but called "unspecified" (input-domain coverage, check 2); and the physical premise.

**Changes.**
- `tests/test_state.py` from #393540's current verifier (same keys and checks): one class per dataset, 28 checks = 28 CTRF records,
  exact Decimal parsing, `_sandbox` / `_Limits` / `test_run_limits`, data outside the working directory, deliverable root-owned,
  no name lookup in the offline probe. `tests/test.sh` zero first. `tests/isolation_check.py`. Tolerances 0.11 / 0.10 / 0.13 unchanged.
- `task.toml`: `turing/stream-engagement-cascades`, v1.1.0, `[verifier] timeout_sec = 5400`, description.
- (Superseded by the venue story below.) **Re-storied, data unchanged:** the third type made up 34-42 % of all events (24-48 per hour, more than chat), implausible for
  tips; the story is now a live-commerce stream (chat messages, likes, orders; orders confirmed by a checkout service that keeps
  the minute; the shared level is the product being presented, about 5 min per product in Taobao/TikTok sessions, Wu et al. 2023).
  Generator, estimator, comparator and controls: comments and docstrings only (tokenize; AST without docstrings identical).
- `instruction.md` (minimal AI edits, **DISCLOSE**; previous text in `dev/task-392869/provenance/instruction_v1_0_0.md`): title;
  "one live-commerce channel, in which a host presents products one after another"; type labels like / order and the order
  recording sentence; the background paragraph now states the profile family and ranges and the level's structure and law
  ($ m_i s_i(\tau) L(t) $, quadratic profile with $ 3 \le d_i \le 8 $, $ -0.5 \le k_i \le 0.9 $; piecewise constant, Poisson jumps,
  independent lognormal values with mean 1 and log-sd 1.1; jump rate open, one-minute correlation at least 0.8); "order-time
  recording"; the evaluation-framed sentences rewritten as requirements (#392762's wording: additional datasets, the per-run
  limits sentence, the six runs one after another, the `socket()` sentence, the reset sentence, exit status, read-only during each
  run, packages in these runs, the accuracy sentence and variant 13).
- Second correct alternative `finer_grid_variant.py` (15-s level step, 81-point grid, another seed), run live; not in the
  tolerance rule. Controls `negative_zero` and `empty_workdir` added. All controls run live (as before).
- README rewritten: expert time, physical premise table with sources, references (checked), data generation, text plots,
  reference vs truth, identifiability with the stated laws, approximations; removed the false claim "correlation at lags beyond
  the 600-s kernel support can only come from the level", the sibling-task names and the design history ("In a first design ...").

Not run (author's decision): blind / model trials. Not run: a local Harbor run of this version.

### 8a. Premise review of the live-commerce story: FAIL -> venue story (2026-11-07/08)

A strict read-only check-10 subagent failed the live-commerce story: kernel density highest at zero delay (about 11 % of responses
within 1 s) for human actions; the purchase funnel inverted (orders above chat, likes too few); the hidden_6 ring and hidden_3's
uncoupled orders; outages vs an "external" checkout service; exponential product durations; 09:30-16:00 = stock-market hours;
citations that did not support their claims. Author chose a machine-generated story. A second precheck failed buyer/seller trade
labels (the hidden_6 ring with 0.06 diagonals contradicts order-sign persistence, Lillo and Farmer 2004) and an automated-hedger
story (drop copies carry ms times; hedgers react in ms; no refractoriness), and recommended types by VENUE, used now:
0 = trades on the primary listing exchange, 1 = trades on other lit exchanges, 2 = off-exchange trades (wholesalers, dark pools)
from a vendor feed that keeps the minute; level = the stock's activity (news, market-wide); outages = lost one-minute capture
files (all feeds together); sessions = 20 non-consecutive trading days without earnings or halts.

- **Data unchanged, files renamed** (story-neutral, so a future re-story never touches the images): `engagement.csv` ->
  `events.csv`, `broadcasts.csv` -> `sessions.csv` (column `broadcast` -> `session`), hidden files likewise; generator re-run
  (numpy 1.26.4): every CSV row and ground-truth value identical; the truth key `tip_time_resolution_s` -> `type2_time_resolution_s`.
  Code: the file names in `estimate.py`, `tests/test_state.py`, `generate_data.py`, `controls.py`, `smoother_core.py`,
  `premise_facts.py`; the local `tip` -> `coarse`. Comments and docstrings of the generator, estimator, comparator, verifier and
  controls neutral ("type 0/1/2", "session", "shared level"), checked by AST equality.
- `task.toml`: `turing/venue-trade-cascades`, description, keyword `market-microstructure`, subcategory "trade cascade modelling".
- README: Difficulty, Physical premise table (schedule, rates, off-exchange share, delays, branching size, coupling patterns,
  activity regimes, level spread and memory with the measured 5-min count autocorrelation, U-shape with the measured 25-36 % of
  trades in the first and last half-hour, minute recording, outages), references checked by web search (Andersen and Bollerslev
  1997; Bowsher 2007; Clark 1973; Filimonov and Sornette 2015; Hardiman, Bercot and Bouchaud 2013; Jain and Joh 1988; Lillo and
  Farmer 2004; Omi, Hirata and Aihara 2017; Rambaldi, Pennesi and Lillo 2015; Tauchen and Pitts 1983; Rosenblatt 2024 industry
  report; ETF Trends industry article); the live-commerce sources removed.
- `instruction.md` (AI edits, **DISCLOSE**, replacing the live-commerce edits of section 8): title "Trade Cascades Across Venues with
  a Shared Activity Level"; first paragraph (one thinly traded stock listed in the United States, 20 regular sessions 09:30 to 16:00 captured by one
  server; non-consecutive trading days without earnings announcements or halts, placed on consecutive days of the data clock);
  file names `events.csv` / `sessions.csv` (column `session`); type labels (primary listing exchange, another lit exchange,
  off-exchange: wholesaler or dark pool); auction trades excluded and same-timestamp prints of one order merged; feeds and the
  minute recording sentence; the outage sentence (one file per minute, runs of files lost, no type recorded); "session" for
  "broadcast" throughout; "activity level of the stock, set by news and market-wide conditions"; "trades" for "events" in the
  outage, output and additional-dataset sentences; "off-exchange time recording".
- Validation re-run on the renamed files (images rebuilt): see section 9.
- Strict check-10 review of the venue story: FAIL on text points (ring mechanism, router clause vs 9-21 s delays, news 7-13 times
  an hour, Hardiman et al. is E-mini mid-price changes with crossover near 10^3 s, missing long memory and day-to-day spread,
  closing auction inside the ETF Trends figure, outage and minute-feed reasons, Rosenblatt figure unverified). Fixed in text only:
  level = large participants starting/stopping + occasional news; hidden_6 explained as a deliberate one-way extreme; delay row
  names slower responders; memory and day-to-day gaps stated with Lobato and Velasco (2000); auction caveat; Rosenblatt 43.97 %
  verified (edition 54, 2023 review). Further instruction edits (**DISCLOSE**): type-2 feed "a vendor's live feed of off-exchange
  trades (the consolidated tape is not licensed)"; outage files "later lost from the archive with a failed storage volume and
  cannot be backfilled"; level sentence "set by which large participants are active (execution algorithms working large orders
  start and stop, market makers widen or withdraw their quotes) and by occasional news"; "US-listed" -> "listed in the United States".
- Third strict check-10 review: FAIL on one text point (the README merged an order's prints across venues, the instruction only
  within one venue; the data hold at most 2 cross-venue lit pairs within 5 ms per set). Fixed; minor points too. Further
  instruction edits (**DISCLOSE**): "the prints of one order are merged into one trade, also when the order was routed across several
  venues (the trade then carries the type of its first print)"; "(the off-exchange part of the consolidated tape is not licensed)";
  "the archive wrote each run of consecutive minute files to one storage volume, runs of these files were later lost with failed
  volumes and cannot be backfilled". `premise_facts.py` prints the first/last half-hour share and the cross-venue 5-ms pairs.
- Fourth strict review: FAIL on README text only (onset scale c >= 3 s not declared as a restriction against ms-onset kernels;
  equal action of the level on the venues without a size; c range of the development data 16.5 s; continuous-session U-shape
  comparison; regime length vs parent-order life). Fixed in the README; `premise_facts.py` prints the off-exchange share by
  half-hour (0.28-0.46) and by 5-min bin (0.09-0.68). No instruction change.
- Fifth strict review (fail-level only): **PASS**. Omi et al. 0.41 and Rosenblatt 43.97 % were confirmed by web search earlier.
