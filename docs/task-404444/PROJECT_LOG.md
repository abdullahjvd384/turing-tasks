# Task #404444 — PROJECT_LOG

## 1. Brief (2026-11-01)

Author's brief: study #393534 (vocal-response-cascades: three-species Hawkes call records, unlabelled co-evoked call
clusters, hidden activity level of unstated form; scored on the response matrix, its spectral radius and the response
fractions) and build a new task of strongly similar mathematical structure with a meaningful new challenge. No model
evaluations. The machine's four cores were busy with the #381774 session; the author frees them on request.

Session start: `make_upload.py --check all` run. Open refusals of other tasks (PLATFORM COPY AT RISK: 392708, 393448,
393474, 393492, 393534, 393540, 394683, mostly the new "per-run limits not enforced" rule) belong to other sessions;
reported to the author, not touched. No folder, log or git history exists for #404444.

## 2. Idea (Phase 1)

Cruxes already used on #393534's model (excluded): bursts with cause inheritance (#393492), storage selection
(#392708), an unrecorded species (#381774), per-call salience (#393474), post-alarm silence (#392739), lockout dead
time (#393448), trading plans (#394683). Solved families (memory `solved-crux-families`) excluded.

Candidates considered:
1. Hidden noise-driven detection loss (undetected calls still evoke responses): needs latent-call augmentation like
   #381774; heavy; overlaps it. Not pursued.
2. Missing species labels for overlapping calls: ignorable when missingness depends only on observed context; a
   careful agent imputes labels inside its EM. Weak. Not pursued.
3. Duplicate detections: rejected in #393534 as weakly identified. Not pursued.
4. Classifier confusion with unknown rates: identifiability doubtful (rotation of latent types). Not pursued.
5. **Level-modulated responsiveness (lead).** The hidden activity level L_i multiplies both spontaneous calling and
   the receiver's responsiveness: a call of species j adds L_i(t) A[i][j] g_j(t - t0) to species i (a motivated
   animal calls more and answers more readily; Markov-modulated Hawkes models in which a hidden regime scales both
   the background and the excitation). L_i has time average 1 over the record, so A is the level-mean response
   matrix. Default attractor: a Hawkes fit with an additive-only level (#393534's reference) estimates the
   call-weighted responsiveness E[L_i | parent] A_ii: parents of species i sit where L_i is high (size bias,
   about 1 + CV^2 plus cascade amplification), so diagonal entries are inflated; off-diagonal ones are not (levels
   independent between species). It also fixes the documented weak spot of the family: in #393534 and its siblings
   the level crux missed by only 1.1-1.6x tolerance; here a wrong level biases the score at first order, and a
   plug-in level (smoother) suffers both attenuation and self-inclusion of the cascade.
   Stability: L must be bounded (saturation) and rho(A) * max L < 1, or cascades explode in high-level periods.
   Prototype generator caps the raw level at 2.4 (about 2.1 after normalisation), rho(A) 0.22-0.34.

## 3. Kill-fast bench (`dev/task-404444/proto/`, 2026-11-01)

`gen.py` (6 bench specs b1-b6: three level forms, co-evoked laws as #393534; 34k-50k calls; response fractions
0.20-0.47; max local branching rho(diag(Lmax) A) 0.47-0.71), `ref.py` (#393534's SEM with level-modulated responses;
modes ffbs / plugin:<min> / one), `constA.py` (= #393534's reference, unchanged), `evalb.py`, `run_jobs.py`,
`jobs_bench.txt` (36 fits). Smoke test (6 sweeps on b1): runs, max |dA| 0.029 already.

Bench results (2026-11-01, one realisation per spec, worst |error| per file; max|dA| / drho / max|df|):

| method | b1 | b2 | b3 | b4 | b5 | b6 |
|---|---|---|---|---|---|---|
| reference (ffbs) | .010/-.006/.010 | .015/+.014/.010 | .010/-.009/.013 | .008/-.003/.011 | .011/-.004/.015 | .009/-.009/.010 |
| #393534 reference (constA) | .114/+.089 | .150/+.135 | .099/+.085 | .068/+.059 | .125/+.093 | .044/+.010/.027 |
| nolevel (L = 1) | .176/+.156 | .217/+.198 | .141/+.134 | .133/+.121 | .195/+.168 | .118/+.084 |
| plug-in smoother 10 min | .111 | .165 | .109 | .065 | .113 | .064 |
| plug-in 30 min | .043 | .075 | .023/-.024 | .005/-.006/.013 | .033/-.051 | .041/-.044 |
| plug-in 45 min | .013/-.018/.021 | .036 | .039 | .030 | .021/-.014/.026 | .033 |
| plug-in 60 min | .022 | .013/+.001/.006 | .061 | .052 | .039 | .029 |
| plug-in 90 min | .054 | .053 | .087 | .078 | .076 | .046 |
| exogenous leave-one-out smoother 5 min | .090 | .124 | .091 | .051 | .098 | .048/-.072 |
| exo LOO 15 min | .042 | .036 | .039/-.056 | .013 | .037 | .041/-.045 |
| exo LOO 30 min | .028 | .033 | .046 | .040 | .056 | .022 |

Reading: the reference is within 0.015 everywhere (information wall passed). #393534's reference (constant
responses, level on exogenous calls only) is biased up on the diagonal on every file (size bias), the no-level fit
by 0.12-0.22. Plug-in level smoothers in the modulated model are biased low at short widths (self-inclusion of
the cascade, noise) and high at long widths (over-smoothing removes the size bias correction); the zero crossing
lies at a different width for each file (plug-in: b4 ~30 min, b1/b5 ~45, b2 ~60; exo-LOO ~20-25 min), so a fixed
width passes at most one or two files. Open risk recorded: a smoother tuned per file could land inside on some files.

## 4. Go/no-go (2026-11-01): GO

New crux (level-modulated responsiveness) defeats #393534's method and the no-level fit by 3-10x any fair
tolerance; co-evoked crux kept from #393534; level smoothers fail overall (file-dependent zero crossing).
Specification changes made after the bench and BEFORE any shipped file was generated (to spread the smoothers'
zero-crossing widths and strengthen the weakest file): hidden_2 tau 3000 -> 4500 s, hidden_3 tau 1600 -> 1300 s,
hidden_6 tau 3600 -> 5400 s and diagonal 0.10 -> 0.15 (rho 0.35). dev_2's matrix lowered (rho 0.389 -> 0.344) to
respect the stated bound rho(A) < 0.36. Hidden seeds 4101-4106 pre-registered (bench seeds 41-46 were the
validation realisations); dev seeds 51-53. The changed specs are validated by the fresh realisations (k = 1) in the
calibration queue.

## 5. Build (2026-11-01)

- `tests/generate_data.py` (#393534's generator with the level capped at 2.4 before normalisation to average 1,
  responses thinned by L_i(t) / max L_i, `level_stats` in the truth). Shipped files generated: 31,594-50,372 calls.
- `solution/estimate.py` = `proto/ref.py` (mode ffbs) with the output wrapper. Correct alternatives ported:
  `mmpp_comparator.py` (12-state MMPP level; Baum-Welch emissions = exogenous + response calls), `ar_level_variant.py`,
  `exact_variant.py` (NMAX 40, 2.0015-s window, 30-s steps, 61-point grid, 500 sweeps).
- Controls: `science_controls.py` (v393534 = #393534's estimate.py unchanged; nococ; nolevel; plugin30/45/60 via
  `control_em.py` = proto/ref.py), `smoother_gpt.py` (s3, s15). Edge specs `edge_specs.py` (level at the 2.5 cap and
  CV 0.7, rho 0.35, c = 2 s, gamma at both bounds, correlation at the bound).
- Production queue `dev/task-404444/evidence/jobs_main.txt` (101 fits, 4 workers, run_queue.py -> main.jsonl).

## 6. instruction.md: drafted by Claude (author's standing choice, 2026-11-01) — disclose every sentence

The author chose "Claude drafts it, every sentence disclosed" (memory `claude-drafts-instructions`, all tasks). The
whole of `tasks/task-404444/instruction.md` was written by Claude Code, following #393534's accepted instruction
(the paragraphs on the development data, files, co-evoked calls, kernel, deliverable, execution limits, sandbox,
packages, pass/fail sentence and closing line are #393534's wording with this task's numbers). Sentences, in order:
1. Title "Vocal Response Cascades Scaled by an Activity Level" (first draft said "Driven by a Hidden Activity Level"; "Hidden" is refused by make_upload.py as evaluation framing).
2. Development data paragraph (#393534 wording): paths; three species, one recorder, classifier, 30 days; no truth.
3. File paragraph (#393534 wording): `calls.csv` (time, species; seconds since 00:00, sorted, ms; labels 0-2),
   `record.csv` (start, end); every call recorded; no call before start influences the recording.
4. NEW level paragraph: each species has an activity level L_i(t) changing randomly (weather, motivation), form
   unspecified, may differ between datasets; exogenous, mutually independent; scaled so that its average over the
   recording equals 1, otherwise stationary; never exceeds 2.5 (generated <= 2.20); SD <= 0.9 x mean (generated
   CV <= 0.59); corr >= 1 - u/1200 (checked numerically, facts.txt).
5. Exogenous calls: intensity L_i(t) s_i(t); daily shape, same every day, may differ by species and dataset, max/min
   within any hour <= 1.8 (generated <= 1.70).
6. Co-evoked paragraph (#393534 wording; "on the activity level" -> "on the activity levels").
7. NEW response paragraph: every call can evoke responses, scaled by the responder's level (merged into one sentence
   with the formula to avoid a restating clause, A1.1); a species-j call at t0 adds L_i(t) A[i][j] g_j(t - t0), contributions add up;
   kernel family and ranges (#393534 wording); meaning of A "while the level of species i equals 1"; spectral
   radius of A below 0.36 (generated <= 0.35); exogenous and co-evoked calls are not evoked by an earlier call.
8. Deliverable paragraph (#393534 wording).
9. Additional datasets: 33,900 to 50,400 calls, at most 1.02 x the largest development dataset (facts.txt:
   33,951-50,372, ratio 1.0109); limits, sandbox, reset, exit status, read-only directories (#393534 wording).
10. Packages (#393534 wording).
11. Accuracy paragraph with the tolerances (filled from calibration) and the variant-13 sentence; closing line.

## 7. Calibration, controls, validation (2026-11-01)

- Production queue (101 fits, main.jsonl): reference 12 calibration fits worst 0.0199 / 0.0197 / 0.0221; comparator
  0.0264 / 0.0194 / 0.0200; exact variant 0.0199 / 0.0175 / 0.0197. Tolerances by rule (1.25 x worst over 36 fits,
  0.005 grid): TOL_A 0.035, TOL_RHO 0.025, TOL_F 0.030. Edge specs (reference): 0.025 / 0.017 / 0.021.
- AR-level variant (#393534's ar_level_variant.py ported, 41-point grid): biased up on 10 of 12 fits (hidden_3
  0.047 / +0.040; hidden_5 +0.025 / +0.027). First classified as a control; then a diagnostic on an 81-point grid
  (ar_fine.py, arfine.jsonl) gave hidden_3 0.020 / +0.015 / 0.009 and hidden_5 0.012 / +0.007 / 0.007: the bias was
  grid coarseness (spacing 0.15 in log L ~ one step's innovation), which matters here because the level enters the
  scored matrix directly. The shipped variant uses 81 points (R.Q = 81) and is the third correct alternative; it was
  run on the six shipped files only (ar81.jsonl) and is not part of the tolerance rule.
- Science controls on the shipped files (worst-error / tolerance per file, control_margins.txt): v393534 1.8-5.7,
  nococ 6.1-13.3, nolevel 4.5-8.3, GPT smoothers 10.7-15.4 (all fail 6/6); plug-in smoothers 30/45/60 min fail 4/6
  each, pass 2/6 each (a different pair per width). OPEN RISK: a per-file width choice could pass.
- Docker (final_validation.sh): offline oracle exit 0, 440 s (3 dev files, loaded host); stream B: all 30 controls as
  expected; fault probes (collection error, time limit, SIGTERM, SIGKILL) leave reward 0; regeneration identical.
  Isolation check: every path PASS except cpu_widen, which was not stopped because the Docker VM was saturated (two
  determinism runs + stream B + two host fits): the probe never obtained more than 2 CPUs of time. Re-run alone.
- Final: AR-level variant on the 81-point grid graded in the verifier: reward 1 (0 of 28 failed). All 31 controls as
  expected (control_results.json; oracle row from the five determinism runs: reward 1, 28/28, byte-identical
  diagnostics.json, 916-1138 s per run of six datasets). Isolation re-run alone: ALL PASS. validation.txt assembled.
  `make_upload.py --check 404444`: OK.
- Not run (author's decision): blind / model trials. Not run (time): local Harbor runs, profile-likelihood scans.

## 8. Task Data Validation auto review (2026-11-01, score 4.7, FAIL) and v1.1.0

Failed only "tests - Correctness, Coverage, and Determinism", check 2 input domain: "The stated family permits the
co-evoked law to depend on the exogenous species (instruction.md), but every graded specification uses one count and
delay law for all three ... The oracle likewise fits one shared count distribution and delay histogram ... a solver that
assumes those laws are species-independent can score 1 without handling a permitted input." Everything else passed.

Root cause: #393534's co-evoked sentence (copied) states a wider class than the generator and the oracle: one
"unspecified law" for number, species and delays that "may depend on the species of the exogenous call". The generator
uses one count law (with P(cluster)) and one delay law per dataset, species i.i.d. from a mixing row that depends on the
exogenous species, delays i.i.d. and independent of species; the oracle fits exactly that (p_n, q[leader, follower],
delay histogram). Same audit found two more unexercised freedoms: the three levels could follow different laws (the
generator uses one law per dataset, independent copies; the oracle shares sigma and p), and `record.csv` is always
start 0 / end 2592000 (hard-codable, unstated).

Fix (no data, verifier or solution change; calibration and Docker validation stay valid): the instruction now states
exactly what varies (v1.1.0). Claude-written edits, for disclosure:
1. File paragraph: "; in every dataset `start` is 0 and `end` is 2592000 (30 days)".
2. Level paragraph: "the levels of the three species are mutually independent and, within a dataset, follow the same law".
3. Co-evoked paragraph: "The number of co-evoked calls per stimulus (possibly zero), their species, and their delays
   within that window follow unspecified laws that may differ between datasets. Within a dataset, the law of the number
   is the same for every species of the exogenous call; given the number, the species of the co-evoked calls are
   independent draws from a law that may depend on the species of the exogenous call, and their delays are independent
   draws from one law, independent of their species. None of these laws depends on the time of the exogenous call or on
   the activity levels, and different stimuli are mutually independent." (replaces the single "may depend" sentence)
README Identifiability: the same facts plus the list of freedoms the hidden files exercise; facts.txt now prints the
co-evoked law and level law per spec and the record start/end values. solution/evidence now ships run_queue.py,
calibrate_table.py, collect_answers.py, control_margins.py, summarize_final.py (listed in its README.txt but missing
from the first zip). task.toml version 1.1.0. Zip rebuilt, `--check 404444` OK, recorded as not uploaded.

Audit of every task (CLAUDE.md): the same sentence is in 381774, 392708, 392739, 393474, 393534 (generators identical:
one count and delay law per dataset); 393492 and 394683 already use the narrowed form. `make_upload.py` now refuses the
old sentence (REVIEW_CHECKS C2.0); those five show it (PLATFORM COPY AT RISK for the uploaded ones). Reported to the
author; not edited here (other sessions' tasks).

## 9. Platform result and cleanup (2026-11-02)

v1.1.0 uploaded 2026-11-02 (register: sha256 8094325fefdb, seeded by hand and confirmed with `--mark-uploaded`).
Author: every platform check passed and both models failed pass5. Task done.
Cleanup: the 52 untracked regenerable data files (dev/task-404444/cal/**/calls.csv, record.csv; proto/bench/**/*.csv,
*.npy; 19 MB) deleted; regenerate with tests/generate_data.py (--only / --seed-offset) and proto/gen.py. WSL
validation folders (~/motiv404444-final, ~/motiv404444-controls) and the images motiv404444-agent/-verifier removed.
Committed evidence (dev/task-404444/evidence, logs, stored estimates) kept.
Note: the re-skin gate added on 2026-11-02 (`make_upload.py`, after #392708's Run Checks refusal) now flags this task
against #393534 (instruction 95 %, code 89 %) and its siblings; the platform accepted it before the gate existed. A
rework would mean a new task written from scratch; author's decision.
