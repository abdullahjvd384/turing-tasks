# Project log — TB-Science task #393474 (`backup-window-rate-limited-kernel-errors`)

Built with Claude Code on 2026-10-21 at the author's request: "a new mathematics task (applied mathematics,
formal mathematics, operations research or statistics), exceptionally challenging and research-level,
original, rigorous and objectively verifiable, different from the existing ones; follow every project and AR
requirement (qualityChecks, pass5RewardValidation); **no blind trials or other model trials** (credit limit,
time); essential static review instead; do not claim checks that were not run; maximum speed and parallelism".

Metadata: `mathematical-sciences` / `statistics` / `point processes: self-exciting process inference from
rate-limited event logs with untyped suppression counts and latent suppressed events`; schema 1.4 new
structure (`turing/backup-window-rate-limited-kernel-errors`).

## 1. Design choice

Base: #393540's difficulty core, unchanged (the hidden persistent backup-load level shared by the three types,
form unstated and different between datasets: jump / log-OU / semi-Markov; heavy-tailed truncated power-law
kernel shared by every pair; outages; verifier with every current isolation / framing / allowlist rule). Its
sampled-logging layer (independent thinning) is NOT reused.

**New layer: one shared rate limiter with untyped suppression counts** (journald's per-unit "Suppressed N
messages", kernel printk rate limiting). Each backup window is cut into intervals of W s (30 or 60) from its
start; of the errors of ANY type in an interval (outside outages, which cover whole intervals), the first K
(2-4) are logged with time and type, the rest are suppressed and only their number per interval is logged
(`suppressed.csv`: start, end, count). Suppressed errors still trigger later errors. Unlike thinning, the
missingness is selected by the burst itself (an interval is suppressed only when it is busy) and the lost
events have unknown types as well as unknown times; their number is known exactly.

Reference (`solution/estimate.py`): #393540's stochastic EM and level HMM; imputation blocks are (kind 0) outage
pieces of at most 20 s (unknown count; Ogata-thinning independence MH as before, with logging probability 0)
and (kind 1) one block per suppressed interval with exactly `count` points of unknown time and type in
[last logged error of the interval, interval end). Each kind-1 point is moved by a single-point independence
MH step on (time, type) jointly with a piecewise-constant proposal proportional to the intensities on a
64-cell grid (derivation in the `gibbs_blocks` docstring). Start: suppressed points uniform after the
interval's last logged error, types in proportion to that interval's logged errors.

### Design iterations (negative results kept here, not shipped)

1. **Per-type limiter, W = 60 s, K = 2** (2026-10-21, hidden_1): ignoring suppression fails badly (maxA 0.219,
   rho -0.200, maxf 0.154), but placing the known per-type counts uniformly in the rest of the interval is
   almost unbiased (0.027 / +0.042 / 0.061). At **W = 300 s, K = 4** uniform placement was still accurate
   (0.017 / +0.003 / 0.033). Reason: the scored quantities integrate over the heavy-tailed kernel (median
   delay about 11 s, 90 % quantile about 140 s for c = 4.5, gamma = 0.5), so where a suppressed error sits
   inside its interval hardly matters. Per-type limiting was therefore dropped: once the counts are used it
   is not a crux.
2. **Shared limiter (untyped counts), W = 60 s, K = 3**, balanced matrices (hidden_1): reference 0.018 /
   +0.019 / 0.028; uniform times + types from the interval's logged errors 0.128 / +0.042 / 0.035 (cross-type
   excitation credited to the burst's own types); uniform times + the dataset's logged type shares 0.052 /
   +0.039 / 0.065. The type mix of suppressed vs logged errors differed by at most 0.06 on balanced matrices.
3. Hidden matrices of hidden_2, hidden_4, hidden_6 made heterogeneous (one type far burstier than the others,
   as when one failing disk floods the log); W / K varied per dataset (dev (60,3), (30,2), (60,4); hidden
   (60,3), (30,2), (60,3), (60,4), (30,2), (60,3)). hidden_2: reference 0.043 / -0.002 / 0.020; global-share
   fill 0.086 / -0.024 / 0.092.

4. First pass over all six hidden sets (reference / global-share fill, maxA / rho / maxf): hidden_2 0.043 /
   -0.002 / 0.020 vs 0.086 / -0.024 / 0.092; hidden_3 0.015 / +0.002 / 0.006 vs 0.051 / -0.030 / 0.078;
   hidden_4 0.027 / -0.017 / 0.019 vs 0.078 / -0.050 / 0.042; hidden_6 0.045 / +0.042 / 0.065 vs 0.071 /
   +0.026 / 0.134; **hidden_5 (then W = 30, K = 2) 0.060 / -0.096 / 0.096** vs 0.095 / -0.077 / 0.068: every
   diagonal entry underestimated by the reference too (0.24-0.27 vs 0.30), so the file, not the fill, was
   the problem (strictest limiter + most outage time, 13 %, + the smallest level spread). Following the rule
   "change the data, never the tolerance", hidden_5's limiter was set to W = 60, K = 3 before calibration.
   hidden_2 keeps (30, 2), so the hidden suite still uses both stated intervals.
5. With (60, 3) hidden_5 was still off (0.055 / -0.099 / 0.100). #393540's calibration shows the same
   parameter set biased its reference too (rho -0.055 to -0.071 in all 3 replicates; it set #393540's
   tolerances), so the cause is the set: the longest kernel (c = 12 s, gamma = 0.7, overlapping the level's
   time scale) with the smallest level spread (SD/mean 0.885) and 13 % outage time. hidden_5 now has c = 8 s,
   gamma = 0.6, outage share 0.09 (level, matrix, profile unchanged). Calibration rows of the old hidden_5
   were deleted before the restart; the user asked for maximum speed, so calibration uses 2 replicates
   (24 fits of the two correct estimators) instead of 3.

## 2. instruction.md provenance (DISCLOSE in the AI-assistance statement)

Derived from the author's final #393540 instruction (the version that passed every Task Data Validation
dimension) by substitution of domain terms: nightly batch pipeline -> storage cluster during its nightly
backup window; batch windows -> backup windows; platform-load level -> backup-load level; log-collector
outages -> log-shipper outages; type labels -> disk I/O error, filesystem error, network link reset; title.
Sentences written or changed by Claude (minimal, factual; the author may reword them):
1. removed: the `sampling.csv` sentence, its logging rule and "Given the error times and types, the logging
   decisions are independent of each other.";
2. changed: the outage sentence now ends "; an error that occurs during an outage is never logged or counted.";
3. new paragraph: the shared rate limiter (`ratelimit.csv` with `interval` $ W $ and `burst` $ K $; intervals
   of $ W $ seconds from each window start; every outage covers whole intervals; first $ K $ errors of any
   type logged, the others suppressed; `suppressed.csv` with `start`, `end`, `count`; times and types of
   suppressed errors not recorded);
4. changed numbers in the additional-datasets paragraph: "Their rate-limiter intervals are 30 or 60 seconds,
   and their bursts are between 2 and 4." (replaces the logging-probability sentence); "between 10,100 and
   13,100 logged errors, at most 1.06 times as many as the largest development dataset";
5. changed: the tolerance values (from this task's calibration);
6. changed: the last accuracy sentence is the current repo-standard binary sentence ("Every listed bound must
   hold on every additional dataset; satisfying only some bounds is insufficient, and a single violated bound
   on any one dataset leaves the requirement unmet."), required by `make_upload.py` after #392762's ARs.

## 3. Results (2026-10-21, final data and code)

- Facts (`dev/.../logs/facts.txt`): hidden logged 10,177-13,083 (stated 10,100-13,100), max hidden / max dev
  1.058 (stated 1.06); suppressed 26-33 % of the errors that occur; 1,203-1,621 suppressed intervals; type mix
  of suppressed vs logged differs by up to 0.111 (hidden_2); hour ratio 2.003 (stated 2.1); level SD/mean
  0.885-1.534, one-minute corr 0.807-0.885; kernel c 4-10 s, gamma 0.45-0.65; limiter (60,3), (30,2), (60,3),
  (60,4), (60,3), (60,3).
- Calibration: 2 fresh replicates x 6 sets x {reference, MMPP comparator} (24 fits) + the reference on the six
  shipped files (6 fits). Worst 0.0448 / 0.0417 / 0.0651 (all the reference on shipped hidden_6). Rule
  (smallest multiple of 0.01 >= 1.25 x worst): TOL_A 0.06, TOL_RHO 0.06, TOL_F 0.09. MMPP worst 0.036 /
  0.016 / 0.031. The shipped files were included in the rule because the reference's shipped hidden_6 error
  exceeded every replicate's; they are an independent realisation of the same spec (disclosed in README).
- Verifier controls (final image): all 26 as expected, no reward.json left. Reference 1, MMPP 1, isolation
  probes 1; ignore 18 failed checks, uniform_local 10, uniform_global 5 (hidden_2, _4, _6), session_level 18,
  global_session 18, smoother 1 min 18, 1.5 min 18; exploits / contract controls 0. Reference 1470 s for six
  sets (245 s per set, three streams on 4 CPUs).
- Harbor: oracle 1.0, 0 exceptions, 36 min 24 s (alongside the controls); nop 0.0.
- Regeneration in the image byte-identical (sha256 ground_truth.json b51f0ce3...f20c8); exit-path isolation
  ALL PASS.
- After the controls only docstrings / comments changed in `solution/estimate.py` and `mmpp_comparator.py`
  ("platform-load" -> "backup-load"); no code change.
- Zip: `uploads/task-393474.zip` (66 files, 0.68 MB) built by `tools/make_upload.py 393474`; `--check 393474`
  OK, no ZIP STALE.
- Not run (author's decision): blind / model trials; pass5 robustness unproven by trials. Not run (time):
  per-file profile-likelihood scan (D3b), determinism re-run, a third calibration replicate, calibration
  rows for the shortcut estimators (they are covered by the verifier controls on the shipped files only).
- Open risk: uniform_global passes 3 of 6 hidden sets (fails hidden_2, _4, _6), so the layer's crux alone
  rests on the burstier sets; the level crux fails every shortcut on every set.
- **Before upload, disclose** section 2 items 1-6 in the AI-assistance statement.

## 4. Task Data Validation AR (2026-10-21): FAIL 4.7, "instruction.md - Output contract" check 10 -> fixed

Every other dimension passed (writing quality, author-chosen items, execution contract, scientific validity,
security, similarity, genuine solution, anti-cheat, correctness/coverage/determinism, environment, evaluation
framing). Check 10: "instruction.md:21 says every bound must hold on every dataset, but agent-visible text does
not state that the scoring outcome is binary; the 1/0 reward rule appears only in tests/test.sh:21-23."

**Root cause.** Check 10 is the Data Quality rubric item "Pass/fail structure stated: the text tells the agent
that the outcome is binary and at what unit 'all requirements met' is evaluated (e.g. 'solved only if all 34
instances pass')". The repo's sentence (variant 5 of a series tried on #393540 / #392762) stated a REQUIREMENT
("must hold ... insufficient ... leaves the requirement unmet") and never the TASK's two-valued result. Earlier
variants that passed check 10 did so only with "the outcome is binary" / "all-or-nothing", which the framing
judge rejects as grading vocabulary. Every fix so far copied a judge's ad-hoc rewrite instead of the rubric.

**instruction.md change (by Claude at the author's request; DISCLOSE as section 2 item 7):** "Every listed bound
must hold on every additional dataset; satisfying only some bounds is insufficient, and a single violated bound on
any one dataset leaves the requirement unmet." -> "The task is solved only if every listed bound holds on each of
the six additional datasets, and it is not solved otherwise; satisfying only some bounds is insufficient." (the
rubric's own form: the task's result, its unit, its two values; no "binary", "outcome", "credit", "pass/fail").
Re-read against every dimension: no grading word (framing), no code-like token (writing 7), one restatement
clause kept and the "single violated bound" clause dropped (writing 1, removable repetition).

**Prevention.** `tools/make_upload.py` now requires "task is solved only if ... each/every/all ... datasets",
"not solved otherwise" and "only some ... insufficient" for binary tasks and refuses bare "binary" and
"outcome(s)" besides the earlier phrasings. Self-test on swapped copies of this instruction: all six historical
variants REFUSED, the new sentence OK. `--check all`: every other task is flagged for this sentence (none can be
uploaded with an old variant). CLAUDE.md (Evaluation framing item 6) and REVIEW_CHECKS (A0, A2.3, A5.10) record
the root cause and the lesson: when two judges conflict, follow the rubric item's own example.

No data, tests, tolerances or solution changed: section 3 evidence still describes the uploaded version. Zip
rebuilt: `uploads/task-393474.zip` (66 files), `--check 393474` OK, no ZIP STALE.
Residual risk (stated honestly): both checks are LLM judges; the new sentence has not yet been seen by either.
