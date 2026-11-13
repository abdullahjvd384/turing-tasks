# Task #404404 — signed-flow-reflexivity (PROJECT_LOG)

The slot's earlier task (#404404 listener-pool-dispersion, deleted in commit 013e642f with its folder, dev evidence
and log) is not reused (memory `task-id-reuse`: a new task under a cleared ID is expected). Its log was read only for
its list of excluded / killed ideas (section 2).

## 1. Brief (2026-11-11)

Author's brief: study #393492 (trade-burst-reflexivity) and build a new task of strongly similar mathematical
structure with a meaningful new mathematical challenge (closely related variant; #404460 and #392708 were built the
same way and approved). Adversarial difficulty first; no model evaluations, no benchmark credits; do not touch
unrelated work; pull main first; maximum parallelism (the author said all cores are free and stale jobs of other
sessions may be cleared). instruction.md: Claude drafts it (memory `claude-drafts-instructions`), every sentence listed
for disclosure.

Session start: `git pull` (up to date, 013e642f). `make_upload.py --check all`: refusals / PLATFORM COPY AT RISK on
other sessions' tasks (e.g. #404444, #404488, #404510: variant 13, package rule by the kernel, closure pins, atomic
reward, socket wording, metacharacters in code spans, synthetic plot, live alternatives) reported to the author, not
touched. No stale job: no python / harbor process, Docker Desktop idle. Laptop: 4 logical CPUs, 8 GB RAM.

## 2. What #393492 is, and what its derivatives already used

Inspected: #393492's instruction, README, PROJECT_LOG; #390027's (latest derivative, built today) instruction,
PROJECT_LOG, tests/generate_data.py, solution/estimate.py, test_state.py outline. #393492: three instruments, 30 days;
every decision may be a burst (follow-on trades 0.01-2 s after the primary, any instrument); exogenous primaries a Cox
process (24-h shape x hidden level of unstated form); every trade evokes Poisson(B[i][j]) decisions at truncated-Lomax
delays (2 <= c <= 20 s, 0.4 <= gamma <= 0.9, support 600 s); causes inherited along bursts.
Already used on this family: heritable burst status (#404460), impact-weighted reactions (#392708), cause-dependent
response B0 / B1 (#382876), role-dependent response P / F (#392869), unobserved common shocks (#390027); the deleted
#404404 log adds: co-evoked clusters, storage selection, unrecorded species, per-call salience, post-alarm silence,
lockout dead time, trading plans, level-modulated responsiveness (#404444), temporal aggregation, aftershock
incompleteness, sampled logging, counterfactual load, venue / poll / rounded times; killed: duty cycles, unlogged
masking, Neyman-Scott centres, classifier confusion of TYPES (rotation-unidentified, #404444 section 2; "a linear
correction undoes known confusion", #393492 section 2), duplicates, queue-observed Hawkes, episode urgency (a
time-local smoother recovers it: the crux must vary trade by trade). Solved families: memory `solved-crux-families`.

## 3. Idea: sign-resolved reflexivity under trade-side misclassification

Every decision buys or sells and all its trades share its side. A trade evokes same-side decisions (S, herding /
order-flow following) and opposite-side decisions (O, contrarians / inventory unwinding). The record gives each
trade's side as inferred by a trade-classification rule (Lee and Ready 1991): wrong with an unknown probability eps_i
per instrument, independently. Scored: S, O, the imbalance reflexivity R_imb = rho((S - O)(I + C)) (the per-generation
decay of the expected net signed flow descended from one decision), the endogenous fractions.

Why it is not the killed "classifier confusion": the confusion rate is NOT known, and it is not a rotation of
interchangeable types: buy / sell symmetry plus one anchor identify it, and the only anchor is latent: the trades of
one decision (a burst) share the true side, so within-burst discordance measures eps. Per trade (fine-grained), so no
time-local smoother recovers it.

Default attractors, by construction:
- sides at face value: the contrast S - O shrinks by (1 - 2 eps_i)(1 - 2 eps_j) (0.36-0.71 for eps 0.08-0.20), and a
  model that keeps "all trades of a decision share the side" turns discordant burst trades into fast opposite-side
  decisions;
- eps from close same-instrument pairs (thresholding): fast evocations sit inside the burst window;
- two-stage: side-blind SEM (#393492's model, consistent for S + O), then eps from posterior burst-mate discordance
  and the split from posterior parent-child concordance: parent misassignment to relatives (siblings, grandparents,
  whose sides are correlated) biases the split.

## 4. Kill-fast bench (`dev/task-404404/proto/`, 2026-11-11)

`gen.py` (four bench specs b1-b4 on #393492's model + sides; 24-26k trades; eps 0.08-0.20; R 0.47-0.52, R_imb
0.19-0.30), `ref.py` (#390027's SEM without the shock layer, plus a latent true side per trade: joint Gibbs move of
(label, side) for trades without follow-ons, with the children's side factors; a decision-side pass that flips a burst
with all its trades; eps by complete-data counts), `evalb.py`. 300 sweeps, 4 workers, about 85 s per fit.

### Round 1: one delay kernel per parent instrument for both sides (`proto/r1/`)

Worst |error| S entry / O entry / R_imb (signed) / f:

| method | b1 | b2 | b3 | b4 |
|---|---|---|---|---|
| reference | .020 / .009 / +.013 / .021 | .016 / .021 / -.015 / .031 | .011 / .008 / -.002 / .010 | .018 / .009 / -.021 / .023 |
| face (sides as recorded) | .037 / .113 / -.174 / .045 | .043 / .073 / -.119 / .054 | .061 / .142 / -.208 / .048 | .031 / .087 / -.146 / .031 |
| blind two-stage | .025 / .024 / -.049 / .008 | .024 / .031 / -.052 / .029 | .023 / .019 / -.088 / .012 | .017 / .012 / -.037 / .018 |
| thresh 0.5 s | .023 / .014 / +.029 / .021 | .024 / .024 / +.020 / .029 | .012 / .011 / +.012 / .011 | .013 / .028 / +.048 / .026 |
| thresh 2 s | .025 / .017 / +.038 / .018 | .026 / .022 / +.027 / .029 | .012 / .012 / +.015 / .011 | .010 / .022 / +.028 / .025 |
| nolevel | .034 / .020 / +.020 / .075 | .032 / .034 / -.006 / .082 | .032 / .020 / +.023 / .088 | .022 / .029 / -.007 / .072 |

Reference eps within 0.013. Verdict: face fails by 4-7x; two-stage by 1.2-2.9x (at a tolerance near 0.03); the
threshold estimate of eps passes on 2-3 of 4 files: too weak. Change (physically motivated): side-specific delay
kernels, opposite-side responses fast (inventory unwinding, latency arbitrage: c 2-4 s, gamma 0.6-0.9), same-side
responses slower (followers: c 4-15 s). A discordant close pair is then either a burst with a misclassified side or a
fast opposite-side decision; only the joint model separates the two (burst count / instrument / delay laws vs the
Poisson evocation structure). Single-kernel models (#393492's, the two-stage) are misspecified.

### Round 2: side-specific delay kernels (`proto/out/`, b1-b4 regenerated)

Worst |error| S / O / R_imb (signed) / f; eps error of the reference within 0.021:

| method | b1 | b2 | b3 | b4 |
|---|---|---|---|---|
| reference | .011 / .007 / +.019 / .011 | .021 / .013 / +.004 / .034 | .013 / .006 / -.006 / .009 | .019 / .007 / -.019 / .008 |
| face | .032 / .087 / -.164 / .043 | .030 / .061 / -.097 / .042 | .029 / .125 / -.194 / .057 | .041 / .067 / -.136 / .038 |
| blind two-stage | .019 / .013 / -.052 / .009 | .024 / .037 / -.085 / .014 | .022 / .020 / -.088 / .009 | .020 / .014 / -.012 / .025 |
| thresh 0.2 s | .017 / .015 / +.046 / .008 | .028 / .023 / +.041 / .034 | .012 / .006 / -.005 / .010 | .017 / .029 / +.054 / .013 |
| thresh 0.5 s | .021 / .016 / +.054 / .008 | .035 / .024 / +.051 / .035 | .016 / .006 / +.003 / .008 | .017 / .024 / +.051 / .013 |
| tied kernels | .013 / .009 / +.019 / .014 | .020 / .028 / -.058 / .023 | .014 / .009 / -.019 / .013 | .030 / .011 / -.033 / .020 |
| nolevel | .038 / .004 / +.051 / .060 | .048 / .025 / +.022 / .090 | .042 / .020 / +.022 / .077 | .047 / .016 / +.020 / .072 |

Verdict: GO (threshold and two-stage fail 3 of 4 files; b3, with similar kernels, is the weak file for them).
(First run of round 2: an `xargs -L` continuation bug merged the reference and face job lines; re-run, above.)

## 5. Build, and two physical-premise reviews that changed the model (2026-11-11)

- `tests/generate_data.py` (new code on #390027's generator: sides, side-specific kernels, classification errors),
  3 development specs (seeds 4041-4043), 6 hidden (40401-40406), pre-registered; rates rescaled once from the
  analytic expected counts (before any fit) to about 33,300 trades; level and daily-shape specs as #390027's.
- Verifier and controls (subagent): ported from #390027 / `dev/shared/verifier_template/` (template files verbatim,
  test_state.py adapted to the 4-key contract, one class per dataset); evidence scripts ported (subagent).
- Premise review 1 (read-only subagent, strict check 10, on the generator + draft table BEFORE any shipped file):
  FAIL. (1) Major crypto venues publish the taker side -> story: a data vendor's history of a venue without aggressor
  flags, side estimated from polled book snapshots (vendors flag such sides as estimated). (2) Independent errors of
  same-pair follow-on trades within 2 s are indefensible (same stale snapshot), and that is exactly the identifying
  moment. (3) "Opposite-side faster" was mis-cited (Rambaldi et al. 2017 find the opposite at sub-ms lags): retold as
  REST-polling contrarian / arbitrage bots, an assumption. (4) Sign long memory (Lillo and Farmer 2004) does not apply:
  stated idealisation (no execution beyond 2 s). (5) Accuracy figures: Lee and Ready 1991 for the rule only; Carrion
  and Kolay 2020 and Ma and Zhai 2021 added. Also: eps >= 0.10, daily amplitude <= 0.7, cross-pair routing legs.
- First fix (per-decision error chains) -> premise review 2: FAIL: a stale snapshot is shared by EVERY same-pair trade
  of its polling frame, evoked trades included, with side-dependent correlation (same side: same status; opposite
  sides: exclusive), and kap per dataset needs one poll cycle for all pairs. Adopted the reviewer's fix A: snapshots of
  all three books every 2 s (frames [2k, 2k + 2) on the record clock); consecutive same-pair trades of a frame have
  linked errors with probability kap (same side -> same status; opposite sides -> never both wrong, the later one
  wrong with probability eps / (1 - eps) when the earlier is correct), otherwise fresh; every trade's marginal error
  probability is eps_i. Spec changes (no shipped file existed): eps 0.10-0.22, kap 0.50-0.90 per dataset, amplitude
  <= 0.7, stay probability 0.35-0.60. Two validation runs on the superseded generators were stopped by PID.
- Reference (`solution/estimate.py`): the frame links enter the side Gibbs moves as local terms (a trade given its
  frame predecessor, its successor given it; neighbours are fixed by time, not by labels); the decision-side pass
  evaluates all link terms touching the decision's trades; eps by complete-data shares, kap by a grid maximum
  likelihood over the linked pairs. New control `--indep` (kap = 0). The alternatives share the sampler.

## 6. Spec validation, shipped files, calibration (2026-11-11)

Spec validation (realisation k = 1 of all nine specifications on the final generator, BEFORE the shipped files;
`dev/task-404404/val_eval.txt`): reference worst S 0.022 / O 0.014 / R_imb 0.026 / f 0.019; every shortcut fails at
least one hidden spec (blind 5 of 6, thresh0p5 3, indep 1 (hidden_6 -0.047), tied 2, nolevel 6 through f, face all
three tried). Then `dev/task-404404/prepare_cal.sh`: shipped files from the pre-registered seeds (unchanged since):
hidden 31,514-33,608 trades, development 33,762 / 32,528 / 33,563; k = 1 reference fits reused (byte-identical data).

Calibration (`jobs_main.txt`, 117 fits, all exit 0; 48 correct-method fits: reference k = 0-3, alt_mmpp / alt_ar k =
0, 1). Rule fixed before the results: smallest multiple of 0.005 >= 1.25 x the worst |error|. Worst 0.0242 (S, ref
hidden_6 k2) / 0.0171 (O, alt_ar hidden_4) / 0.0265 (R_imb, alt_mmpp hidden_4) / 0.0226 (f, alt_ar hidden_3 k1) ->
TOL_S 0.035, TOL_O 0.025, TOL_RI 0.035, TOL_F 0.030; worst correct ratio 0.76. Reference on the development files at
most 0.019.

**A control passed (fixed by scoring the error model, no data change).** On the four original checks the threshold
control at 2 s (`thresh2`: eps fixed at the estimate from consecutive same-instrument pairs within 2 s, everything
else exact, kappa free) passed all six shipped files (worst R_imb -0.031 vs 0.035), although its eps is wrong by
0.033-0.076 on every file (reference <= 0.016): with kappa free, the side sampler absorbs much of the eps error in
S, O and R_imb. The threshold family changes sign with the window (0.2 and 0.5 s fail 3-4 files), so a tuned window
passes: the "pick the smoothing level" weakness (memory `solved-crux-families`, fifth family). Decision: the error
model itself becomes a scored quantity, `misclassified_fraction` (each instrument's realised share of mislabelled
trades; truth = the generator's realised share, as for the endogenous fractions), tolerance TOL_E by the same rule.
Scientifically it is the classifier's accuracy per token, the data-quality figure a vendor user needs. Existing
reference and control outputs gained the key from their diag files (the same averaged eps the updated estimate.py
writes, rounded to 4 decimals; smoothers 0); the two alternatives (which did not record eps) were re-run (24 fits).
Instruction edits (to disclose): five keys; fifth bound.

## 7. instruction.md: drafted by Claude (author's standing choice) — disclose every sentence

Written fresh for this task (not an edit of a sibling's text); the execution, sandbox, package, pass/fail (variant 15)
and closing sentences are the repository's current required wording (as in #390027). Paragraphs, in order:
1. Title "Signed Order-Flow Reflexivity from Misclassified Trade Sides"; opening: measure how strongly trades trigger
   same-side and opposite-side trades from 30-day records with partly wrong buy / sell labels; development paths, no
   true values.
2. Record: trades.csv (time in s from midnight before day 1, ms, non-decreasing; instrument 0-2; side buy / sell),
   record.csv (start / end 0 and 2592000); the three related tokens quoted against one currency on a venue that never
   closes and publishes no aggressor flag (premise review 3); vendor history; no trade missing, none before start.
3. Decisions: taker decisions, each buys or sells, all trades share the side; bursts 0.01-2 s on the true clock
   (rounding clause); follow-on trades have no follow-ons; one count law, variance <= 10 (generated <= 1.48); given
   the count, instruments and delays independent, one delay law, the primary's instrument with one probability in
   [0.3, 0.7] (generated 0.35-0.60), otherwise the other two equally; laws not given, the same for exogenous and
   evoked decisions and for buys and sells, not time- or level-dependent; decisions independent.
4. Exogenous decisions: L_i(t) s_i(t), fair-coin sides; daily shape <= 1.8 within an hour (generated <= 1.29); level
   exogenous, independent with one law, log-normal at every t, SD <= 0.9 mean (generated <= 0.869), corr >= 1 - u/1200
   for u >= 30 s (tightest +0.0035).
5. Evocation: S[i][j] gS_j on the parent's side, O[i][j] gO_j on the opposite side, additive; each density in the
   truncated power-law family with its own c in [2, 20] s and gamma in [0.4, 0.9]; S[i][i] exceeds every other entry
   of its row and column of S and O (stated invariant, generated margin >= 0.03); cause inheritance.
6. Classification errors (premise reviews 1-3): vendor snapshots of all three books at 0, 2, 4, ... s (2-s frames);
   every trade mislabelled with probability eps_i; consecutive trades of one instrument in one frame linked with
   probability kappa (same true side: same status; opposite: never both wrong, then eps / (1 - eps)), otherwise
   independent; independent otherwise; symmetric in direction; 0.05 <= eps_i <= 0.23 and 0.4 <= kappa <= 0.92
   (tightened from 0.25 / 0.95 after the edge probe, section 8; generated 0.10-0.22 and 0.50-0.90).
7. D and R_imb: expected same-side minus opposite-side decisions evoked by the trades of one decision; R_imb its
   spectral radius.
8. Deliverable: path, helper files, command, five keys (the fifth, misclassified_fraction, added in section 6).
9. Additional datasets: same windows; 31,000-34,000 trades (generated 31,514-33,608), no more than the largest
   development dataset (33,762); limits, sandbox, reset, exit status, read-only.
10. Packages with the permitted dependencies.
11. Accuracy paragraph (tolerances 0.035 / 0.025 / 0.035 / 0.030 / 0.035 from section 6) and variant 15; closing line.

## 8. Edge-of-class probes (2026-11-11, `solution/evidence/edge_gen.py`, `edge_gen2.py`, `edge_stress.txt`)

Reference on hidden_2 / hidden_5 specifications, seed + 7000 (+ 8000): eps = 0.25 x 3, kappa = 0.95, stay 0.7: hidden_2
R_imb error 0.039 (1.12 of TOL_RI) on seed + 7000, 0.46 on seed + 8000; hidden_5 0.78; eps = 0.05, kappa = 0.4: 0.59;
equal delay densities for both sides at eps 0.25: 0.86. Tightened class eps <= 0.23, kappa <= 0.92 (stay 0.7): 0.76 and
0.59 on two seeds. Fix (instruction only, data unchanged): the stated bounds tightened. Instruction edit to disclose.

## 9. Pre-upload review (read-only subagent, REVIEW_CHECKS + CLAUDE.md, 2026-11-11) and fixes

Blocking, all fixed: (1) two invariants held in all nine specifications without being stated: gamma of g^O exceeds
gamma of g^S for every instrument, and O[i][i] dominates row and column i of O -> stated in the instruction
(paragraph 5; instruction edit to disclose) and checked in facts.py; (2) stale README kernel numbers (opposite side
9-31 % within 1 s, same-side median 7.7-38 s) -> corrected and now printed by facts.py; (3) development history in the
README (why the misclassified fraction is scored, why the class was tightened) -> results only; (4) estimate.py
docstring described the superseded independent-error model and omitted kappa / --indep -> rewritten (docstring only;
the oracle and the alternatives were re-run on the final file, section 10); (5) thin crux evidence -> four more
controls run on the shipped files and graded in the verifier image: thresh3, thresh5 (the threshold estimate of eps
falls and rises again with the window: no window passes) and the two-mistake combinations indeptied, indepthresh2.
Minor, fixed: task.toml probe budget comment (720 s, 4320 s); the alternatives' independence claim (one also changes
the endogenous-fraction estimator); the smoothers' degenerate R_imb = 0 stated, their informative failure is through f;
the back-filled misclassified fraction of replayed controls stated. Kept: both alternatives share the reference's
label / side sampler (stated in the README); the class-edge attack covers eps / kappa / stay probability and tied
kernels (burst-count variance, extreme kernels and the level bounds are inherited from #390027's validated class).

## 10. Final validation (final version, real images, 2026-11-11)

Calibration and controls: sections 6 and 9, `solution/evidence/calibration_table.txt`, `control_margins.txt` (every
negative control fails 3 to 6 of 6 files; narrowest: indep, 1.08 / 1.29 / 1.38 / 1.0008 on four files). Docker
(`dev/task-404404/evidence/run_final.sh`, then `run_final2.sh` after the docstring fix; `solution/evidence/validation.txt`):
offline oracle (agent image, --network none, solve.sh) exit 0, 267 s, artifact sha256 = solution/estimate.py
(b1052e2b...); five verifier runs on it: reward 1 each, 40/40, sessions 551-793 s, byte-identical diagnostics.json
(sha256 f2038c39...); in-image errors at most 0.016 / 0.014 / 0.021 / 0.019 / 0.014 (worst ratio 0.64; not added to the
calibration rule). alt_mmpp live reward 1 (650 s for six files), alt_ar live reward 1 (1290 s); all 41 controls as
expected (incl. the four package bypasses, direct_dependency 1, the three isolation probes 1, the four added controls
0); fault probes (collection error, 20-s backstop, SIGTERM, SIGKILL) leave reward.txt = 0; regeneration byte-identical
incl. ground_truth.json (sha256 adcb0166...). The first stream-A round (pre-docstring file) also gave reward 1 five
times (logs in dev/task-404404/evidence/logs/final_pre_docfix/). Exit-path isolation check: every path passes except
`cpu_pinned` (this laptop's Docker VM over-reports CPU time, 10.7 s in 5.0 s; template unchanged, as on #390027).
The first Docker launch failed with Wsl/Service/WSAETIMEDOUT (free RAM about 0.5-0.9 GB); the relaunch ran.
`make_upload.py --check 404404`: OK. Not run (author's decision): blind / model trials. Not run (time): local Harbor
runs, profile scans, a `--no-cache --pull` fresh-build comparison (both images were built today from the pinned
Dockerfiles copied verbatim from #390027, whose fresh-build check matched).

## 11. Author actions

1. Review instruction.md (drafted by Claude; sentences in section 7, edits in sections 6, 8, 9) and disclose it.
2. Optionally run a `--no-cache --pull` fresh-build comparison of both images.
3. Upload uploads/task-404404.zip, then `python tools/make_upload.py --mark-uploaded 404404`.
4. Open risks: no trials (pass5 robustness unproven); narrowest crux margins indep (hidden_6 1.0008, three other files
   1.08-1.38) and tied (1.01 on hidden_1); both correct alternatives share the reference's sampler (stated); the
   misclassified fraction was added as a scored quantity after the thresh2 control passed the four original checks
   (section 6; the shipped data were not changed); README longer than the 40-90-line guide (premise and controls
   tables required); cpu_pinned isolation path fails on this laptop's Docker VM only.

## 12. L2 review REJECTED (2026-11-14, score 4.67): Writing quality check 1; v1.0.1 rework

Review (reviewer Saurabh), only failing item "instruction.md - Writing quality and form", check 1: "this entire backstory
sentence is removable without losing a contract requirement: 'The instruments are three related tokens quoted against
the same currency on one venue that never closes and does not publish which side of a trade was the aggressor; the
record comes from a data vendor's history of that venue.'" The judge passed the objective-first opening and classed
the invocation, no-network / unprivileged-user, socket, package and "Packages installed during development ..."
sentences as grading-interface conditions, not narration (no change to them).
Upload status: the register said NOT-UPLOADED 2026-11-11, but the reviewer quotes this version, so v1.0.0 was
uploaded by the author; `uploads/task-404404.zip` on this laptop was still the deleted listener-pool design (built on the
other machine). The register is corrected when the v1.0.1 zip is built.

Instruction fix (drafted by Claude; disclose both edits):
1. Paragraph 2: the flagged sentence deleted (its story is in the README's Physical premise); "It misses no trade between
   `start` and `end`, and no trade occurs before `start`." -> "`trades.csv` lists every trade between `start` and `end`,
   and no trade occurs before `start`." (its antecedent was the deleted sentence's "record").
2. Paragraph 6: "The vendor inferred every `side` by comparing the trade with its latest snapshot of the instrument's
   order book, and some labels are wrong. Snapshots of all three books are taken together at times 0, 2, 4, ...
   seconds on the record clock, which split the record into 2-second frames." -> "Each `side` label was inferred from
   the latest snapshot of the order book of the trade's instrument; snapshots of all three books are taken together at
   times 0, 2, 4, ... seconds on the record clock, which split the record into 2-second frames." ("The vendor" lost its
   antecedent; "some labels are wrong" only restated the next sentence's eps_i: the next likely check-1 flag.)
Every other sentence re-read against "which requirement is lost if it is deleted?": none found.

Rules added since v1.0.0 (CLAUDE.md: a rework is rebuilt under every current rule; `--check 404404` REFUSED 3):
- invariant ledger: `dev/task-404404/invariant_ledger.txt` (invariant_audit.py: no SPECS parameter constant; 24
  relations, each stated; the oracle relies on none unstated), ALL STATED.
- exact CPU-limit enforcement: `dev/shared/cpu_watchdog_fix.py` on tests/test_state.py and isolation_check.py (new paths
  cpu_pinned_long, cpu_thread_widen). The rest of tests/ is byte-identical to `dev/shared/verifier_template/`
  (test.sh, Dockerfile, isolate_packages.py; test_state.py differs only in the task's contract and tolerances).
- shipped evidence with a failing record (validation.txt: cpu_pinned FAIL): re-validated, below.
estimate.py, data, truth, tolerances and task.toml limits unchanged; task.toml version 1.0.1.

Validation infrastructure: v1.0.0 ran on the other machine (WSL, bind mounts); this laptop has native Docker Desktop
only, so the evidence scripts are ported from #390027 v1.0.1 (docker create / cp / start, CPU sets): run_controls.py,
offline_oracle.py, verifier_runs.py, probes.py, probe_readonly.py (names, the five output keys, the replay list and the
error keys changed); final_validation.sh (bind mounts) removed from solution/evidence; driver
`dev/task-404404/evidence/run_v101.sh`.

Prevention: `make_upload.py` refuses a non-opening venue / exchange / vendor / market story sentence with no number,
code token or math (it matches the rejected sentence and no current folder); CLAUDE.md (background-only rule),
REVIEW_CHECKS A1.1, LESSONS_LEARNED. Audit of the other 28 instructions (read-only subagent): no pure-story venue
sentence; story clauses carrying numbers (#382876, #392708, #393445, #393492, #394683, #404460) and other borderline
sentences reported to the author, not changed (other sessions' tasks).

Validation v1.0.1 (this laptop, 2026-11-14; `dev/task-404404/evidence/run_v101.sh`, logs in `evidence/logs/v101/`,
shipped summary `solution/evidence/validation.txt`): images built from the unchanged pinned Dockerfiles; offline oracle
exit 0, 167 s, artifact sha256 = solution/estimate.py (b1052e2b...), development outputs identical to v1.0.0; five
verifier runs on it: reward 1 each, 40/40 (40 unique CTRF records), 314-390 s, diagnostics.json byte-identical to
v1.0.0 (f2038c39...); alt_mmpp live reward 1 (306 s), alt_ar live reward 1 (636 s); all 39 other controls as expected,
every failure count equal to v1.0.0; fault probes (collection error, 20-s backstop, SIGTERM, SIGKILL) reward 0;
read-only probe PASS; regeneration byte-identical (ground_truth.json adcb0166...); exit-path isolation ALL PASS
(cpu_pinned and cpu_pinned_long with output; cpu_widen and cpu_thread_widen stopped). Fresh build
(`dev/task-404404/evidence/fresh_build_check.sh`, shipped `fresh_build.txt`): both images rebuilt with --no-cache
--pull identical to the validated ones (distributions and 6789 / 7259 installed files); oracle outputs, one verifier
run (reward 1, same diagnostics.json) and the 8 package controls reproduced. README validation paragraph and runtime
line rewritten from these numbers (cpu_skew.sh and the cpu_pinned exception removed).

Personal information: the shipped evidence of v1.0.0 (validation.txt) carried `/home/abdul/...` and
`/mnt/c/Users/abdul/...` paths, and the first v1.0.1 logs `C:\Users\<name>\...`; replaced by `<repo>\`.
`make_upload.py` now refuses a home-directory path in any folder file (forward-only: not applied to platform copies,
since no reviewer flagged it). It currently blocks the next build of #382876, #390027, #392739, #392869, #393492,
#393534, #404444, #404460 (reported to the author; other sessions' folders not changed).

Zip: `python tools/make_upload.py 404404` (61 files), then `--mark-uploaded 404404 --on 2026-11-14` (register: the
v1.0.0 platform copy itself is not available on this laptop) and `--check 404404`: OK.
Not run (author's decision): blind / model trials. Not run (time): local Harbor runs, profile-likelihood scans.

Author actions: disclose the two instruction edits above (drafted by Claude); upload uploads/task-404404.zip as the
rework of #404404.
