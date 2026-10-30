# Task #393534 — power-grid cascading line trips with common-mode trips (PROJECT_LOG)

The platform id #393534 held two earlier tasks (smFRET photon kinetics, deleted 2026-10-24, commit ac129fa; ticket-queue
lost demand, removed 2026-10-30, commit b214739). The author confirmed on 2026-10-30 that the id is reused for a new task.
Nothing of the earlier designs (design, generator, estimator, instruction) is reused.

## 1. Brief (2026-10-30)

Author's brief: study #381730 (hawkes-branching-inference) and build a new task of similar mathematical structure with a
meaningful new challenge. Author's choices (questions, 2026-10-30): reuse id 393534; cross-domain adaptation with a new
crux, not a second #392708; **Claude drafts instruction.md and lists every sentence for disclosure**. No model trials.

Session start: `make_upload.py --check all` run. Other tasks' open refusals (381774 and 393540 PLATFORM COPY AT RISK;
393413/393445/393448 ZIP STALE / REFUSED; 17 tasks UPLOAD STATUS UNKNOWN) were reported to the author, not touched.

## 2. Idea (Phase 1)

Taken from #381730: a self-exciting (Hawkes) process with a truncated power-law kernel, scored on the branching matrix,
its spectral radius and the realised endogenous share, with a hidden persistent exogenous level of unstated form.

New domain: sequence-of-events records of transmission-line trips in three regions of a power system. Propagation
(an outage overloads or destabilises other lines) is the scored branching. New crux: **common-mode trips**: one external
cause (lightning, a shared tower or relay misoperation) trips several lines within about 2 s. They are initiating
(exogenous) events, yet look exactly like very fast propagation. A Hawkes fit, even with the correct hidden-level
model (#381730's reference), reads them as propagation. The weather level is the hidden persistent level.

Rejected without prototype (argued): triggered-window recording (selection by an observed-data stopping rule is
ignorable, bias small); state-dependent productivity (linear functional, constant-A fit stays nearly unbiased);
timestamp rounding (mathematically the #393474 suppressed-interval block); jittered timestamps (pair counts are
jitter-invariant, generic second-order route survives); duplicate reports (identified only through sterility,
weak).

## 3. Kill-fast prototype (`dev/task-393534/proto/`, 2026-10-30)

`sim.py` (3 regions, 30 continuous days, Markov-jump lognormal level per region, diurnal shape, common-mode clusters
within 2 s, truncated Lomax propagation kernel), `em.py` with three fits: `plain` (#381730's EM adapted to a
continuous record), `cm` (plain + mean-field common-mode followers of background events, delay histogram on (0, 2] s),
`censor` (lags <= 2 s excluded from propagation, A corrected by the parametric kernel).

Round 1 (kernel c in [1, 10] s, ~60k trips): plain maxA +0.21 / rho +0.25 / f +0.21..+0.28; cm (unbounded kernel) +0.13;
cm with stated bounds +0.09 / +0.11 / +0.10, c at the lower bound; censor W=2: maxA 0.11, W=3: 0.16. Propagation as
fast as common-mode trips makes the split unidentifiable in practice.

Round 2 (stated c in [2, 20] s, generated c in 3-14 s, ~35-45k trips):

| file | plain maxA / drho / max df | censor (W=2) | cm mean-field |
|---|---|---|---|
| p1 | 0.146 / +0.161 / +0.164 | 0.151 / -0.144 / -0.156 | 0.059 / +0.068 / +0.067 |
| p2 | 0.109 / +0.120 / +0.120 | 0.150 / -0.146 / -0.150 | 0.029 / +0.032 / +0.037 |
| p3 | 0.339 / +0.257 / +0.366 | 0.166 / -0.163 / -0.155 | 0.065 / +0.062 / +0.062 |

Reading: both shortcuts miss by 0.11-0.37, with opposite signs. The mean-field reference still has a same-sign bias of
+0.03..+0.07 with c at its lower bound: the mean-field approximation lets fast propagation absorb part of the
common-mode bursts. Next: an exact-structure stochastic EM (Gibbs over parent labels, follower clusters only on
background leaders, zero-inflated cluster counts) to test the information wall before any build.

Round 3 (2026-10-30, `proto/sem.py`, exact latent structure: Gibbs over labels background / common-mode follower of a
background trip / propagated child, unrestricted cluster-count law p_n via Janossy ratios, FFBS level paths, M-step each
sweep, 300 sweeps, last 150 averaged): p1 maxA 0.012, drho +0.012, df <= 0.012; p3 maxA 0.007, drho -0.001,
df <= 0.004; ~120 s each (single thread, two at once). Information wall passed.

## 4. Go/no-go (2026-10-30)

GO. Shortcuts (plain Hawkes + level, censored short lags) miss by 0.11-0.37 on every file, mean-field common-mode by
0.03-0.07 (same sign), the exact-structure reference by <= 0.012. Author asked to "start building the task properly"
after the go/no-go question. Design decisions: kernel scale stated c in [2, 20] s (round 1 showed c down to 1 s leaves
fast propagation and common-mode trips practically unseparable); common-mode window W = 2 s stated; level form varies
between datasets (Markov jump, log-OU, semi-Markov), stated only through a correlation bound; no recorder gaps.

## 5. Build (2026-10-30)

- `tests/generate_data.py`: 9 specifications (dev seeds 31-33, hidden 3101-3106), level form per dataset (jump,
  logou, semimarkov), common-mode laws poisson / geom / fixed, delay shapes exp / unif / beta. Validated on one fresh
  realisation of every specification (seed + 1000, `dev/task-393534/evidence/val_ref.jsonl`): reference worst
  0.022 / 0.016 / 0.018 (A / rho / f) BEFORE the shipped files were generated; then shipped from the pre-registered
  seeds (offset 0), unchanged since.
- `solution/estimate.py` = `proto/sem.py` with the task's file format (`proto/make_estimate.py`).
- Main queue (`evidence/jobs_main.txt`, 3 workers): reference on shipped hidden 1-6 (one OneDrive "Bad file
  descriptor" crash on hidden_3, re-run in queue b), 7 science controls x 6 files, comparator, replicates k = 2, 3.
  Reference on all 18 hidden fits so far: worst 0.022 / 0.016 / 0.018.
- Controls (shipped hidden 1-6, worst check per file): plain 0.14-0.46, censor2 0.08-0.17, meanfield 0.04-0.09,
  nolevel 0.04-0.07, hourblocks 0.05-0.10, GPT smoother s3 0.17-0.47, s15 0.19-0.47 (`evidence/summarize_controls.py`).
  The level crux (nolevel, hourblocks) is the weaker one: misses on every file but by about 1.5-3x the expected
  tolerance, not by a wide margin; the common-mode crux misses by 3-15x.
- Comparator (`solution/evidence/mmpp_comparator.py`, 12-state MMPP level) v1 (free transitions, posterior-mean
  level in the label sweep): biased low on every shipped file (-0.03..-0.12 in rho); the free chain switched every
  few minutes, against the stated bound. v2 imposed the bound (leave probability <= 60/1200 per step): still -0.03
  to -0.06 on three replicates. v3 (current) draws one level path from the MMPP posterior per sweep instead of the
  posterior mean (as #393474's comparator did). v1/v2 results in main.jsonl are superseded (not used by
  `calibrate_table.py`).
- New platform rules of 2026-10-30 (L2 review of #393448, `docs/LESSONS_LEARNED.md`): verifier rebuilt from
  #393448's `tests/test.sh` and `test_state.py` (protected zero, diagnostics.json); task renamed
  `turing/grid-cascade-propagation` (three words); second correct alternative: `solution/evidence/ar_level_variant.py`
  (log-AR(1) level on the grid, FFBS with a full transition matrix, phi >= exp(-60/1200)) and
  `solution/evidence/exact_variant.py` (reference without its approximations: no cluster cap, 2.0015-s window,
  30-s steps, 61-point grid).
- Class-edge stress datasets (`evidence/edge_specs.py`): c = 2 s in every region, gamma at both bounds, least bursty
  and end-of-window common-mode laws, level at the correlation and spread bounds.

## 6. instruction.md: drafted by Claude (author's choice, 2026-10-30) — disclose every sentence

The author chose "Claude drafts it" for this task. The whole of `tasks/task-393534/instruction.md` was written by
Claude Code, following #393474's accepted structure (the paragraphs on execution limits, sandbox, packages,
pass/fail sentence and the closing line are #393474's wording with the task's names and numbers). Sentences, in
order (all Claude-written):
1. Title "Cascading Line Trips with Common-Mode Causes and a Weather Level".
2. Development data paragraph: dataset paths; one power system, three regions, sequence-of-events recorder, 30 days;
   no ground truth.
3. File paragraph: `trips.csv` (time, region; seconds since 00:00, sorted, ms resolution; labels 0-2), `record.csv`
   (start, end), every trip between start and end recorded, no trip before start influences the record.
4. Weather-driven trips: intensity L_i(t) s_i(t); shape same every day, may differ by region and dataset, max/min
   within any hour <= 1.8 (generated <= 1.71); level form unspecified, may differ between datasets, exogenous,
   regions independent, stationary; SD <= 0.9 x mean (generated <= 0.80); corr bound 1 - u/1200 (generated forms
   satisfy it, `generate_data.py` docstring, `facts.txt`).
5. Common-mode paragraph: the cause of a weather-driven trip may trip further lines in any region, 0.01-2 s after it;
   law unspecified, may differ between datasets, may depend on the leader's region but not on time or level, causes
   independent; the record does not mark causes.
6. Propagation paragraph: linear Hawkes, kernel A[i][j] g_j, truncated power law on [0, 600] s, 2 <= c_j <= 20,
   0.4 <= gamma_j <= 0.9; meaning of A; weather-driven and common-mode trips are not caused by an earlier trip.
7. Deliverable paragraph (#393474 wording, keys propagation_matrix / propagated_fraction).
8. Additional datasets: same format, regions, common-mode window, 30-day record; 26,700 to 45,500 trips, at most 1.07
   x the largest development dataset; limits, sandbox, reset, exit status, read-only directories (#393474 wording).
9. Packages (#393474 wording).
10. Accuracy paragraph with the tolerances and the variant-13 sentence; closing line.

Instruction edits after the first draft (also Claude-written, for the same disclosure): added the common-mode joint-law
clause ("within a dataset this law may depend on the region of the weather-driven trip but not on the time of that
trip or on the weather level, and different causes are mutually independent"); tolerances 0.035 / 0.030 / 0.040
filled in; "its statistical behaviour" -> "the statistical behaviour of each level", "Its standard deviation" ->
"The standard deviation of $ L_i(t) $" (pronoun rule).

## 7. Calibration, controls, final validation (2026-10-30; PC restarted mid-queue at ~12:55, 9 jobs re-run)

- Comparator v3 (sampled MMPP path): worst 0.023 / 0.016 / 0.015 on 12 fits; the posterior-mean level of v1/v2 was
  the cause of their low bias. AR-level variant (12 fits) worst 0.0265 / 0.0219 / 0.0303; exact variant (12) worst
  0.023 / 0.016 / 0.017; reference (24) 0.022 / 0.016 / 0.018; class edge (4) 0.019 / 0.014 / 0.012.
- Tolerances by rule over 60 fits: 1.25 x 0.0265 -> 0.035, 1.25 x 0.0219 -> 0.030, 1.25 x 0.0303 -> 0.040.
- Controls in the verifier image (`dev/task-393534/evidence/final_validation.sh B`): all 29 as expected (three
  correct alternatives and three isolation probes 1, everything else 0). Margins per file (`control_margins.txt`):
  plain 3.7-11.7x, censor2 3.0-5.4x, smoothers 4.3-12.0x, meanfield 1.06-2.30x, nolevel 1.10-1.61x,
  hourblocks 1.40-2.57x. OPEN RISK: the level crux and the mean-field common-mode variant fail by narrow margins on
  some files (1.06x meanfield on hidden_3, 1.10x nolevel on hidden_6); a model with a reasonable but imperfect
  level or a slightly better common-mode approximation could land inside on a file; it must pass all six.
- Stream A: offline oracle run 263 s (agent image, --network none); five verifier runs on the identical artifact,
  reward 1 each, 27/27, byte-identical diagnostics.json, 335-437 s per run. Fault probes leave reward 0; isolation
  check ALL PASS; regeneration byte-identical (ground_truth sha256 054276ac...).
- `make_upload.py --check 393534`: OK. Zip `uploads/task-393534.zip` (52 files, 1.65 MB), `--mark-not-uploaded`.
- Not run (author's decision): blind / model trials. Not run (time): local Harbor runs, profile scans.

## 8. Author actions

1. Review instruction.md (drafted by Claude, every sentence listed in section 6) and disclose it.
2. Upload `uploads/task-393534.zip`, then immediately `python tools/make_upload.py --mark-uploaded 393534`.
3. Decide on the open risk above (narrow margins of the level crux); strengthening it means new level specs,
   regenerated data and a full re-run (about 4-5 h).

## 9. Task Data Validation auto review (2026-10-30, score 4.3, FAIL) and v1.1

Failed: instruction.md Execution contract (check 6) and task Scientific validity (Physical premise). Everything
else passed (Writing quality, Author-chosen items, Output contract, Security, Similarity, Genuine solution,
Anti-cheat, Correctness/coverage/determinism, Environment, Evaluation framing).

1. **Execution contract, check 6:** "tests/test.sh also applies timeout --kill-after=20 3900 to the entire pytest
   session. That aggregate wall-clock deadline ... is not disclosed." Root cause (deeper than the disclosure): the
   bound copied from #393448's test.sh was BINDING: the stated per-run limits allow 120 s (network probe) + 300 s
   (package probe) + 6 x 600 s = 4020 s > 3900 s, so a program within every stated limit could be cut off. Fix: the
   session backstop is now 4800 s (never reachable by a compliant program; arithmetic in test.sh), [verifier]
   timeout_sec 5400 above it, and the instruction states "The six runs are made one after another, and no limit
   applies to their combined time beyond the 600 seconds of each run." Audit of every task: only #393448 has a
   session bound, also 3900 s against a worst case of 4020 s (same defect; owned by another session, reported to the
   author, not edited).
   Minor note of check 2 also fixed: ms rounding can put a recorded co-evoked delay up to 1 ms outside 0.01-2 s;
   the instruction now says so.
2. **Scientific validity, physical premise:** 26,700-45,500 line trips in 30 days (890-1,517/day) for one power
   system, against a few per day in utility records. Root cause: the identification needs ~30k events per dataset,
   which no single grid produces; the framing, not the mathematics, was wrong. Fix: the same data and model
   re-told as passive acoustic monitoring of three calling species at one recorder (300-500 detected calls per
   species per day, below the calling rate of one chorusing male; stimulus-co-evoked calls within 2 s as
   disturbance / heterospecific alarm calling; counter-calling responses over seconds; activity level persisting
   25-60 min with a daily cycle). README has a "Physical premise" paragraph with references and the model's
   idealisations. Names: `calls.csv` (time, species), keys `response_matrix` / `response_fraction`, task
   `turing/vocal-response-cascades`, version 1.1.0.
   Data: the generator's simulation code and seeds are unchanged; every data row of every file is identical
   (checked row by row against the v1.0 files; only the header and file names changed), truth values identical.
   Identity check (`solution/evidence/identity_check.txt`): every method (reference, three alternatives, seven
   science controls) re-run with the renamed code on hidden_1 (and the reference on dataset_1) reproduces its
   stored v1.0 estimate value for value; the stored estimates were then moved to the new file hashes
   (`rekey_answers.py`). Calibration numbers are therefore unchanged. Docker validation re-run in full on v1.1
   (logs/final; v1.0 logs kept in logs/final_v10).
   Instruction: re-written by Claude for the new domain (same structure and numbers; every sentence is Claude's,
   for disclosure); added sentences: combined-time sentence, ms-rounding clause.

## 10. Upload of v1.1 (2026-10-30)

Author uploaded `uploads/task-393534.zip` (v1.1, sha256 42032ab8db35...) to the platform; recorded with
`make_upload.py --mark-uploaded 393534`, `--check` OK. Platform status at upload report: cheat trials and oracle
done, agent (pass5) runs in progress. Next: if any model solves it, strengthen the level crux first (narrowest
margins: nolevel 1.10-1.61x, meanfield 1.06-2.30x, hourblocks 1.40-2.57x of tolerance).

Platform result (2026-10-30): all checks passed; both models failed pass5. Evaluation comment submitted by the author.
