# Task #381775 — PROJECT_LOG

The platform id #381775 held an earlier task (removed as done in commit adf90e6; its Identifiability paragraph became
`dev/shared/identifiability_example.txt`). Nothing of the earlier design (design, generator, estimator, instruction)
is reused; the id is reused for a new task as the author's brief names it (memory `task-id-reuse-workflow`).

## 1. Brief (2026-11-01)

Author's brief: study #381730 (hawkes-branching-inference) and build a new, complete task that is strongly similar in
mathematical structure and reasoning, by **cross-domain adaptation** (as #393534 did), with a meaningful new
mathematical challenge; adversarial difficulty is the top priority. No model trials, no benchmark credits. All four
cores are used by another session (#393545); ask the author to free them before heavy jobs. instruction.md: Claude
drafts it and lists every sentence for disclosure (memory `claude-drafts-instructions`).

## 2. Idea (Phase 1)

#381730: three-type linear Hawkes order flow; truncated power-law kernels per triggering type ($ 1 \le c_j \le 10 $ s,
$ 0.4 \le \gamma_j \le 0.9 $, support 600 s); background = time-of-day shape x hidden activity level of unstated form
(correlation bound $ 1 - u/420 $); sessions; recording outages in which events continue and trigger. Scored: branching
matrix entries, spectral radius, endogenous fractions.

Cruxes already used by sibling tasks (not reused): co-evoked clusters (#393534), level scaling responses (#404444),
unrecorded species (#381774), storage selection (#392708), post-alarm silence (#392739), salience dispersion
(#393474), burst inheritance (#393492, #404460), split orders (#394683), lockout / dead time (#393448), poll censoring
(#393406, #393413), sampled logging (#393540), clock offsets per week (#393445), synaptic depression (#393545),
sub-threshold ETAS triggering (old #393492). Solved families (memory `solved-crux-families`) excluded.

Candidates considered and rejected on paper (reasons):
- Rate-dependent detection (media saturation in conflict data, STAI): an unknown thinning driven by the latent rate is
  not identified (a thinned Cox process is again a Cox process); ETAS domain already used.
- Independent per-event recording latency (displacement) alone: once stated, a latent-time EM with a free delay
  histogram solves it, and with a smooth delay law spread wider than the kernel core the response direction is
  barely identified (deconvolution). Kept only as part of the chosen design.
- Renewal (regular) exogenous arrivals (RHawkes): its bias has the opposite sign to the level crux (the two
  mistakes can cancel), and no natural domain with three single-source streams.
- Operational-time kernels (delays scale with the level): mass preserved, bias about 5 % of A.
- Coincidence-gated recording, complex contagion, regime-switching A: too close to #392708 / #404444 / #393545.
- Near-critical cascades absorbed by a level: information wall (the correct method itself is imprecise).

**Chosen (kill-fast pending): cross-domain to critical care — ICU alarm / intervention cascades with deferred
charting.** Types: 0 physiological-monitor alarms, 1 infusion-pump alarms (stamped by the devices at their true
times), 2 nursing interventions (recorded at the time the chart entry is SAVED). Interventions cause artefact alarms
within seconds (patient handling; Drew et al. 2014), alarms cause interventions (nurse response). New crux:
**observation time depends on the cascade itself.** The nurse saves the entry a random delay D0 after the intervention
(law not given: real-time bedside entries mixed with later entries), and the bedside terminal cannot save while an
alarm is active (Q = 60 s after every alarm): a save attempt during an alarm burst is deferred to the end of the burst.
An intervention that triggered alarms is therefore recorded AFTER the alarms it caused. Consequences:
- Recorded order is not causal order: a Hawkes fit on recorded times reads intervention -> alarm as alarm ->
  intervention (direction reversal; A[0][2] collapses, A[2][0] and A[0][0] inflate).
- The textbook repairs fail by construction: shifting by a constant, or a latent-time EM with an iid delay law (free
  histogram) — the delay is not independent of the cascade (selection on the outcome).
- The exact observation rule creates a deceptive, self-consistent "reversed" explanation (every intervention charted
  at once, deferred ones being responses to the burst) that is a local optimum of the likelihood: an estimator must
  reach the global one.
- #381730's hidden-level crux is kept.

## 3. Kill-fast bench (`dev/task-381775/proto/`)

`gen.py` (constant exogenous rates: isolates the charting crux), `sem.py` (stochastic EM; modes `naive` = recorded
times, `iid` = latent times with an iid free-histogram delay, `exact` = the stated rule, `oracle` = true times; latent
intervention times moved by exact Gibbs on an event-refined grid given all other times, then parent labels for the
M-step).

Debug file (3 days, 741 interventions, 55 % deferred), truth A[0][2] = 0.50, A[2][0] = 0.30:

| mode | A[0][2] | A[2][0] | A[0][0] (0.15) |
|---|---|---|---|
| naive | 0.069 | 0.251 | 0.418 |
| iid delay | 0.048 | 0.007 (A[2][2] 0.33) | 0.374 |
| oracle | 0.508 | 0.320 | 0.173 |
| exact (first runs) | 0.13-0.26 | 0.39-0.41 | 0.28-0.37 |

Sampler bugs found and fixed: (1) the delay histogram was initialised uniform per bin (bins of unequal width put
100x more density below 1 s); (2) grid points without jitter put every real-time save at D0 = 0 exactly and fed a
self-reinforcing atom into the histogram M-step; (3) cells straddled histogram edges.

30-day bench p1-p3 (2026-11-01/02, deferred share 44-48 %), first sampler:

| fit | p1 max dA | p2 max dA | p3 max dA | note |
|---|---|---|---|---|
| naive (recorded times) | 0.428 | 0.328 | | A[0][2] 0.07 for 0.50 / 0.40 |
| oracle (true times) | 0.020 | | | information wall fine |
| exact, start at recorded times | 0.300 | 0.258 | 0.290 | reversed explanation |
| exact, start at TRUE times | 0.302 | 0.260 | | same reversed answer |

Diagnosis (sharp test: one Gibbs pass at the TRUE parameters must leave the label-based A at the truth): the pass
dragged A[0][2] from 0.50 to 0.42 and moved deferred latent times into the busy periods (0.77 vs 0.68). **Bug (4):**
the latent-time move scored only the events after the NEW time, so the loss of children lying between the old and the
new time was never counted: moving an intervention past the alarms it caused was free. Fixed in `proto/sem.py` and
`ref/estimate.py` (score every event in (min(old, new), max(old, new) + 600]). After the fix the pass keeps A[0][2]
at 0.50-0.51 and the inside share at 0.67-0.69 (truth 0.68): the sampler is calibrated. The bench above is void;
rerun with the fixed sampler (`proto/out2/`), with an audit variant prepared in case the free delay law is not
identified: a random 8 % of interventions carry the observer-noted true time (`audited_time`).
(OneDrive locks broke two runs, "Bad file descriptor": fit data now live in C:/Users/abdul/work381775.)

Fixed-sampler bench (`proto/out2/`, 2026-11-02; prototype without level, 80 sweeps from the recorded times):

| fit | p1 max dA / max df | p2 | p3 |
|---|---|---|---|
| exact charting rule, free delay law | 0.025 / 0.024 | 0.019 / 0.017 | 0.039 / 0.008 (not converged) |
| exact + 8 % audited true times | 0.021 / 0.019 | 0.016 / 0.005 | |
| iid delay, free histogram (no deferral) | 0.126 / 0.073 | 0.058 / 0.048 | |
| naive (recorded times, first sampler) | 0.428 / 0.467 | 0.328 / 0.468 | |
| oracle (true times) | 0.020 / 0.016 | | |

**Go decision (2026-11-02):** with a correct sampler the free delay law IS identified (exact fits within 0.02-0.04
without any anchor); the audit is dropped (less disclosed, harder). The careful-agent shortcut (latent times with an
iid free delay law) settles at a biased answer: A[2][0] 0.18 for 0.30 on p1 (alarm-caused interventions are charted
late because their own alarms keep the terminal busy). Open: the SEM converges slowly (A[0][2] overshoots by about
+0.1 within 16 sweeps, then drifts back; A[2][0] creeps up for 80+ sweeps) -> more and cheaper sweeps; per-run limit
raised to 1800 s if needed (#393490 precedent).

## 4. Build (2026-11-02)

Full generator `tests/generate_data.py` (seeds 41-43 dev, 4101-4106 hidden; 10 stays of 72 h, Cox level of three
forms, charting rule; audit dropped). Estimators in `dev/task-381775/ref/`: `reference.py` (MH latent times, free
level jump law, 29-bin delay histogram; becomes `solution/estimate.py`), `estimate.py` (grid Gibbs, log-normal level
law, 18 bins: the independent comparator `grid`), `fine_variant.py` (30-s / 61-point level, 15 proposals, 1500
sweeps), modes `naive`, `iid`, `busystart`, `--nolevel`, `--smooth W` for the science controls. Fit outputs and
calibration realisations: C:/Users/abdul/work381775/{stage,cal,edge}.

Convergence: the grid-Gibbs SEM needs several hundred sweeps (A[2][0] creeps up); MH sweeps are about 5x cheaper
and stationary after about 200 sweeps: 1000 sweeps, second half averaged, 330-400 s per file with four fits at once.

Reference on the shipped hidden files (k0): max |dA| 0.014-0.033, |drho| <= 0.010, max |df| <= 0.028.
Oracle (true intervention times, same model): hidden_1 0.014.

Science controls on the six shipped hidden files (400 sweeps, MH base), worst per file:

| control | max dA | drho | max df |
|---|---|---|---|
| naive (recorded times) | 0.27-0.51 | -0.12 to -0.22 | 0.38-0.63 |
| iid_delay (latent times, iid free delay law) | 0.108-0.204 | +0.01 to +0.04 | 0.016-0.118 |
| busy_start (deferred entries at busy start) | 0.15-0.40 | -0.21 to -0.35 | 0.36-0.63 |
| nolevel (profile only, charting exact) | 0.053-0.070 | +0.041 to +0.081 | 0.054-0.128 |
| smoother 5 / 15 / 45 min | 0.050-0.075 | +0.032 to +0.081 | 0.049-0.128 |

## 5. instruction.md (drafted by Claude: every sentence to disclose)

The author's standing choice (memory `claude-drafts-instructions`): Claude drafts instruction.md. The first draft
(ICU story, 2026-11-02 night) was replaced on 2026-11-02 09:45 by a fresh draft for the service story (section 6).
Every sentence of the current `tasks/task-381775/instruction.md` was written by Claude; paragraphs:
1. Title "Self-Inflicted Alerts under Automated Remediation"; one regional cluster of several hundred replicas,
   alert pipeline, remediation controller; development data location, true parameters not supplied.
2. `events.csv`: columns, clock, millisecond stamps; type 0 application alerts, type 1 infrastructure alerts (raw
   alert events before deduplication or grouping, not pages, stamped when they fire); type 2 remediation actions at
   the audit-store insertion time; the store stamps on insertion, no start field.
3. `epochs.csv` (epoch, start, end); ten 72-h epochs, first at 07:00, 6-h drains while another region serves,
   nothing during drains, every alert of an epoch present.
4. Exogenous rate L_i(t) s_i(t): the diurnal-profile bound (1.8 within any hour), level of undisclosed law that may
   differ between sets, sources per type (client traffic and dependencies; platform faults; metric thresholds and
   maintenance schedules not in the file), unaffected by the events, thirty levels independent with one law, same
   distribution at every time of an epoch, sd <= 0.9 mean, corr >= 1 - u/1200.
5. Cascades: stateless webhook, no cooldown, concurrent actions; disruption from the action's start; alerts provoke
   alerts; three-type linear Hawkes in true time (true time of an action = its start), truncated power-law kernel
   per parent type (1 <= c_j <= 10 s, 0.4 <= gamma_j <= 0.9, support 600 s), meaning of A[i][j], no children after
   the epoch end.
6. Audit writer: record handed over D after the action begins (action plus verification); trigger-agnostic runbook,
   D independent of everything including the cause, law undisclosed, 0 <= D <= 300 (per-action timeout),
   P(D <= 2) >= 0.25; debounce: held while an alert fired within the previous 60 s (including alerts the action
   provoked), inserted at the earliest later instant with no alert in the 60 s before, otherwise immediately;
   memory-only queue stopped without a flush at the drain, so records after the epoch end are lost (the action still
   had its effects); one type-2 row per inserted record; the files show no start times, holds or causes.
7. Deliverable and output contract (`cascade_matrix`, `caused_fraction`).
8. Six additional datasets (same layout, schedule, writer rule, bounds; 17,400-21,400 events, fewer than the largest
   development dataset), the limits sentence (1200 s, 2 CPUs, 4096 MB, 10240 MB), sequential runs without a combined
   limit, unprivileged user without network in an empty working directory that is `$HOME`, empty Numba cache, sandbox
   sentence, reset sentence, exit status 0, writable only the working directory and `/tmp`, package allowlist.
9. Accuracy requirement with the tolerances and the variant-13 sentence.
10. The required last line.

## 6. Re-story to service operations (2026-11-02, author's decision)

Two checks on the morning of 2026-11-02 refused the ICU version before upload:
- `make_upload --check`: the new similarity gate (tools/similarity.py, after the #392708 Run Checks refusal). The
  instruction was 65 % similar to #393534 (limit 50 %), and the solution code 51-59 % to seven tasks. The cause was
  the generic harness copied from #404460 (isolation_check.py, final_validation.sh, run_controls.py, controls.py,
  collect_answers.py, solve.sh at 82-100 %); estimate.py itself was at 40 %.
- Strict check-10 reviewer (read-only subagent): likely FAIL. Nurse responses were generated at a median of 4-16 s
  against a published median of about 10 min (Bonafide et al. 2017); pump alarms at 142-251 per bed-day against
  about 2-5 per patient-day; the 60-s busy terminal had no real counterpart. The rows contradicted the literature by
  more than 10x, so wording could not fix them.

Options put to the author: re-story keeping the data, rescale the ICU model (about 1-1.5 days of compute), or upload
with wording only. The author chose the re-story. Same numbers, story moved to one web service's alert pipeline
and automated remediation controller. A second strict check-10 review of the new story found that every row passes
with stated design facts and no parameter change. All ten required sentences are in the instruction and the README
premise paragraph: raw alerts not pages; stateless webhook without cooldown; trigger-agnostic runbook with D
including verification; disruption from the action's start; exogenous action sources; stamp on insert with no start
field; trailing-edge debounce over a memory-only queue killed at the drain; regional drain; blast radius; "recycle a
node" dropped, because its durations exceed the 300-s timeout mass.

Changes, none of which alter a number:
- generate_data.py: docstring, `stays()` -> `epochs()`, `stays.csv (stay, admission, discharge)` ->
  `epochs.csv (epoch, start, end)`, SPECS key `chart` -> `audit`. Regenerated, every `events.csv` and
  `ground_truth.json` is byte-identical to the previous files (checked with cmp).
- tests/test_state.py copies `epochs.csv`.
- estimate.py, grid_comparator.py, fine_variant.py: comments and docstrings re-worded token by token (restory.py in
  the work directory), identifiers `adm/dis/dis_s/dis_i/stay_of/Q_BUSY/busy_periods` renamed, reader -> `epochs.csv`
  (start, end). Old and new code give byte-identical output on dataset_1 (short runs of the reference default and
  `--smooth` paths, the grid comparator and the fine variant: validation.txt). The stored replay estimates (keyed by
  SHA-256 of events.csv, unchanged) therefore stay valid.
- The generic harness moved to dev/task-381775/evidence/ (not shipped); run_fit.sh and run_queue.sh removed from the
  shipped folder (copies of dev/ref/run_ref.sh and dev/cal/run_queue.sh). Similarity after the change: instruction
  29 % worst pair, solution code 41 %.
- instruction.md re-drafted (section 5), README re-written with the premise table, task.toml name
  `turing/remediation-audit-cascades`.
- Final validation redone on the new version (offline oracle, five verifier runs, all controls, fault probes,
  isolation, regeneration).

The first final validation, on the ICU version before the change, ran runs 1-4 with reward 1 and identical
diagnostics.json, and every control as expected. It is superseded.

### 6.1 REVIEW_CHECKS audit of the re-storied folder (read-only subagent, 2026-11-02 10:45)

Fixed:
- instruction: "Writing is possible only in the working directory and /tmp" was false (/var/tmp, /dev/shm are
  writable; the verifier purges them) -> the #392739 wording "read-only during each run; temporary files can be
  written to the working directory or /tmp". The accuracy sentence was put in requirement form.
- The log-OU level is piecewise constant on a 10-s grid, so corr >= 1 - u/1200 fails pointwise for lags below 22 s
  (premise_facts.txt: dev_2 11 s, hidden_2 4 s, hidden_5 21 s). The instruction now states the bound for u >= 30 s,
  and the README Identifiability paragraph says why.
- The premise-table numbers had no shipped source -> new premise_facts.py / premise_facts.txt (generator re-run with
  the shipped seeds, exact kernel quantiles); the table was rewritten from it. The load-level row is marked "stated
  design".
- README: task-ID port narrative removed; smoother described as the reference's `--smooth` plug-in; approximation
  sizes stated (fine_variant vs reference at most 0.0068 / 0.0047); development-history sentence (first sampler)
  removed; 720 -> 715 s and the note that the comparator is graded by replay; "Not run (author's decision): blind /
  model trials".
- tests/test.sh and task.toml comments: the limits probe (300 s) was missing from the session bound (7620 -> 7920
  s, still under 8400 / 9000). Comment-only change. The five verifier runs use the corrected image (A2 rebuilds
  it); the controls ran on the image with the old comment.

### 6.2 Final validation of the new version (2026-11-02)

- Offline oracle run: exit 0, 1731 s (with the controls stream and two idle-priority equivalence fits running),
  artifact sha256 0e5fc12f... = solution/estimate.py.
- Controls: 27 of 28 as expected. empty_workdir scored 0 (expected 1). Cause: a control-program bug, not a verifier
  bug. controls.py listed the working directory only after importing the reference, and numba creates
  NUMBA_CACHE_DIR (<workdir>/.numba) when the reference's cache=True functions are defined. Fixed: controls.py takes
  the listing at program start (_START_LISTING) and is re-run alone. Any other task whose controls.py imports a
  numba reference with cache=True has the same flaw.
- Isolation check: cpu_widen FAIL (exit 0, the widening program finished unflagged). It ran next to the 2-CPU oracle
  container on a saturated 4-CPU VM, so it could not get more than 2 CPUs. The same check passed in the ICU-version
  run with identical tests. It is re-run alone.
- Regeneration inside the verifier image: hidden files, ground_truth.json and the development files identical.
- Five verifier runs on the identical oracle artifact: reward 1 each, 28 of 28 passed, diagnostics.json
  byte-identical (MD5 2791b76c...). Run 5 ran alone: test session 1058 s, about 165 s per hidden file. Runs 1-4 ran in pairs: 1828 and 2139 s.
  The parallel pair clobbered lines of determinism.log; the log was rebuilt from the stream output.
- Re-run alone: empty_workdir reward 1 (expected 1). Isolation check ALL PASS (cpu_widen flagged: 20.6 s CPU in 5.4 s).
  Controls: 28 of 28 as expected.
- Reward fault probes (collection error, time limit, SIGTERM, SIGKILL): reward 0 each.
- README placeholders filled (timing, validation, controls table from make_controls_table.py);
  solution/evidence/validation.txt written. make_upload --check 381775 OK; similarity worst 32 % / 39 % (#393534).
  Zip built: uploads/task-381775.zip (48 files). Recorded as NOT uploaded.
- Open: not run (author's decision): blind / model trials. The smoother controls fail by only 1.20x on their best
  file. Instruction drafted by Claude (§5): disclose.

## 7. Auto Review FAIL (2026-11-02) and fix (v1.0.1)

Auto Review 4.3 FAILED on two items:
- **Writing quality, check 1:** the instruction opened with scenario background ("A production web service, one
  regional cluster of several hundred container replicas, is watched by an alert pipeline and repaired by an
  automated remediation controller.") before the objective.
- **Scientific validity, criterion 1 (real workflow):** "an audit writer that deliberately withholds remediation
  records whenever alerts fire is a designed component with no operational reason given".

Everything else passed, including check 10 (physical premise).

Fix. The writer rule, data, tests and estimator are unchanged, so no re-validation was run. Instruction edits,
drafted by Claude, to disclose:
1. Paragraph 1 replaced by an objective-first opening: "Estimate how strongly the alerts of a web service and the
   actions of its automated remediation controller trigger one another: the cascade matrix of a three-type Hawkes
   process and the share of each type's events that have a parent event, from event logs in which each action is
   timed by the insertion of its audit record, not by its start. Three development datasets from one regional
   cluster are in ...; their true parameters are not supplied."
2. The "writer debounces against alerts" sentence is replaced by an operational reason. The writer links every
   record to the incident the alert correlator forms. The correlator keeps the cluster's current incident open
   until 60 s pass without an alert. Records handed over while an incident is open are held, so that they are not
   linked to a group that is merged away later, and are inserted when the incident closes. The rule is identical.
3. "Its queue" became "The writer's queue".

A read-only strict-review subagent found a hole in edit 2: with one cluster-wide incident nothing is ever merged
away. Edit 2 was replaced, and further cuts were made:
2'. "The alert correlator groups the raw alerts of the cluster into incidents for the record (incidents are not
    paged): an incident opens with an alert of type 0 or 1, takes in every further such alert, and closes when 60
    seconds pass without one. Each audit record carries the summary of the incident it falls in (its alerts and
    affected services), which is final only when the incident closes, so the writer holds a record handed over while
    an incident is open, ... and inserts it when the incident closes, ...". The rule is unchanged.
4. "the writer is stopped without a flush at the drain" became "the drain kills the writer without a flush".
5. "(the runbook reports only whether the repair succeeded)" was added after "Nothing in the files tells when an action began".
6. Deleted as restatement or background: "The store stamps a record on insertion, and a record has no field for the
   start of its action." and "The sources differ by type: client traffic and dependencies for type 0, platform
   faults for type 1, and metric thresholds and maintenance schedules that do not appear in the file for type 2."
   README keeps both facts.
task.toml version 1.0.1.

README: the summary, the Difficulty and Physical premise text, the writer table row (incident grouping windows:
PagerDuty time-based grouping, Alertmanager group_wait/group_interval, Chen et al. 2020) and the idealisation "one
cluster-wide incident at a time". task.toml: the description and the subcategory.

Audit of the other tasks for the same defect: every other instruction opens with the data locations, an input
contract that earlier reviews only noted and never failed, so none opens with backstory.

## 8. Second Auto Review FAIL (2026-11-02, score 4.7) and fix (v1.0.2)

Only Scientific validity failed, on criterion 1 alone: "the designed cluster-wide incident rule groups every raw
alert, regardless of service, then delays unrelated action records until that incident closes. No operational reason
is given for withholding those audit records rather than recording actions promptly and finalising the incident
summary later." Writing quality now passes.

Fix. The rule, data, tests and estimator are unchanged. The incident/correlator story is replaced by a confirmation
gate, a standard practice: the alarm-free bake time of deployment pipelines, canary analysis, `minReadySeconds`.
Instruction edits, drafted by Claude, to disclose:
1. Type-2 `time`: "... the moment the audit store inserted the action's record after the repair was confirmed, which
   is not when the action began."
2. "An action's runbook finishes $ D $ seconds after the action begins." This replaces "An action's record is handed
   to the audit writer $ D $ seconds after the action begins, once the action and its verification are complete."
3. The correlator/incident sentences and the writer-queue sentence are replaced by five sentences:
   - the append-only ledger of completed repairs (attempts are not entries; the store's own clock, no client-supplied
     time);
   - confirmation by an alarm-free health gate;
   - why the gate is cluster-wide (an action disturbs the service through its dependencies; a raw alert carries no
     link to the action that provoked it), including the triggering alert and the provoked alerts;
   - checked at the finish and continuously afterwards, with no timeout (persisting alerts page the on-call
     engineer), "so the record is inserted at the earliest instant at or after the finish with no alert in the 60
     seconds before";
   - the webhook intake keeps no state, only pending confirmations are held in memory, and the drain stops the
     controller without completing them.
4. The last sentence is now "Every inserted record is exactly one type-2 row at its insertion time: nothing in the
   files tells when an action began, whether its confirmation waited, or which event caused which."

A read-only strict-review subagent anticipated objections (a)-(g) before the rebuild; each is pre-empted by one of
the clauses above.

README: the summary, Difficulty and Physical premise text, the gate row (Liguori 2020; Beyer et al. 2018, ch. 16;
Kubernetes `minReadySeconds`), the drain row, the idealisation and the references (Chen 2020, PagerDuty and Fluent
Bit removed). "writer rule" becomes "gate rule"; "record delay" becomes "runbook duration". The Difficulty
overclaim is fixed: an action is recorded after the alerts it set off before the gate passed. task.toml: the
description, the subcategory, version 1.0.2.

## 9. Auto Review PASSED (2026-11-02)

v1.0.2 (rework zip of b8f30f0) passed Auto Review; recorded with --mark-uploaded. Not run (author's decision): blind / model trials.

## 10. L2 review REJECTED (score 4.73, 2026-11-18) and rework v1.1.0

Reviewer feedback: every item 5 except "tests - Correctness, Coverage, and Determinism" (1): "the two claimed correct
alternatives were graded through cached-answer replay, not through complete live executions of their alternative
estimators under the stated two-CPU, 1,200-second-per-dataset contract ... Provide successful full-verifier execution
evidence for two defensible correct alternative implementations, including their rewards and numerical
diagnostics." (The #393474 finding; this platform copy, v1.0.2 of 2026-11-02, predates the live-alternatives rule.)

Session-start `make_upload --check 381775`: REFUSED by 24 rules added since v1.0.2. On a rework every current rule
applies, so v1.1.0 fixes all of them, not only the reviewer's item:
- live alternatives within the per-run limit (the review item; README said "graded by replay");
- independent load levels of the three types (#392762 L2 2026-11-14, Physical premise): a stated common factor
  L_i = C D_i, which changes the generator, the data, the reference, both alternatives, every calibration fit and
  every control. The check accepts only a stated common factor (no README-justification route); the three streams
  share the cluster's client-load stress, the argument the #392762 judge used;
- whole-class tolerance rule (#392762 L2 2026-11-17): edge fits enter the rule (reference 4 per edge, alternatives 2);
- verifier template (runtime gate, exact CPU limit, atomic reward publish, kernel-enforced package rule, one CTRF
  record per check, no parametrize), pinned dependency closure in both Dockerfiles;
- instruction: variant-15 pass/fail sentence, `socket` system-call wording, no regex metacharacters in code spans,
  permitted dependencies named, `HOME` wording;
- invariant ledger, synthetic-data text plot with the reference comparison in the README.

### Specification v1.1.0 (pre-registered before any fit on the shipped seeds)
Level: L_i = C D_i, C and the D_i each a mean-1 log-normal factor of its own form (jump / logou / semimarkov), the
D_i one law, the four paths mutually independent and exogenous, fresh per epoch. Per dataset (common | type):
dev_1 jump .45/2400 | logou .40/1800; dev_2 logou .50/3000 | semimarkov .30/2000; dev_3 semimarkov .45/2000 | jump
.45/2400; hidden_1 jump .50/2700 | semimarkov .35/1800; hidden_2 logou .55/3000 | jump .35/2400; hidden_3
semimarkov .40/1600 | logou .40/2000; hidden_4 jump .40/1500 | logou .40/3000; hidden_5 logou .45/2000 | semimarkov
.40/1500; hidden_6 semimarkov .55/3600 | jump .40/2700 (log-sd / tau s). Total log-sd 0.57-0.68 (v1.0.2: 0.55-0.70),
cross-type correlation of log levels 0.50-0.71. Every other parameter of every specification unchanged.
New seeds: development 51-53, hidden 4121-4126, edges 4911-4912 (v1.0.2: 41-43 / 4101-4106 / 4901-4902, superseded).
Bench realisations (seed offset 9, i.e. seed + 9000): never shipped, never in the tolerance rule.
v1.0.2 files kept in dev/task-381775/superseded/v1.0.2_indeplevel/ (generator, solution, README, instruction,
ground truth, verifier) and superseded/v1.0.2_harness/.

Physical premise: a read-only strict check-10 reviewer (subagent) read the generator and the planned premise row:
no parameter change needed; wording fixes (dev/task-381775/v2/premise_draft.txt): C is the cluster's client-load
stress (failure rates rise more than in proportion with workload, Iyer et al. 1986), scheduled maintenance belongs to
D_2 only, "magnitudes: stated design", idealisations and Difficulty item 2 name the common factor, diurnal-row note.

Estimators: solution/estimate.py gets `JumpFactor` (free jump law per factor on the 41-point grid; Gibbs within the
sweep: the D_i given C, then C given the D_i; the C/D split pinned by moving whole grid steps from C to the D_i so
that C's mean log value stays 0; the product is unchanged); `--level indep` is the v1.0.2 model (control).
grid_comparator.py: the same structure with log-normal jump laws centred at 0 (`LogNormalFactor`).
fine_variant.py is derived from estimate.py by dev/task-381775/v2/make_fine.py (constants only).

### instruction.md v1.1.0 (drafted by Claude, author's standing choice): disclose these sentences
Every other sentence is unchanged from v1.0.2 (sections 5, 7, 8). Changed:
1. Level (replaces "$ L_i $ is a load level that fluctuates randomly inside each epoch, with a law that is not
   disclosed and need not agree between sets. Each level is unaffected by the events. Within a set, the thirty levels
   (three types times ten epochs) are independent processes with one common law, the distribution of $ L_i(t) $ is the
   same at every time $ t $ of an epoch, its standard deviation is no larger than 0.9 times its mean, and corr(...) >=
   1 - u/1200 for every lag u >= 30 seconds within an epoch."), five sentences:
   "$ L_i $ is a random load level, the product $ L_i(t) = C(t) \, D_i(t) $ of a common factor $ C $, shared by the
   three types, and a type factor $ D_i $." / "In each epoch the four factor paths $ C $, $ D_0 $, $ D_1 $ and $ D_2 $
   are mutually independent and exogenous: no event influences them." / "Paths of different epochs are independent
   and follow the same laws." / "The forms of the factors are not given and may differ between sets and between $ C $
   and the type factors, which share one law." / "Each factor $ X $ is log-normal with the same distribution at every
   time $ t $ of an epoch, and corr(X(t), X(t+u)) >= 1 - u/1200 for every lag u >= 30 seconds within an epoch; the
   standard deviation of $ L_i(t) $ is at most 0.9 times its mean." (log-normal: true of every factor in every
   dataset, now stated per the input-domain coverage rule; the reference does not use it.)
2. Output contract: "whose entry `cascade_matrix[i][j]` estimates" -> "in which entry $ j $ of inner list $ i $
   estimates" (no regex metacharacters in code spans).
3. "the writer rule" -> "the confirmation gate" (stale v1.0.0 term).
4. Sandbox: "in an empty working directory that is also `$HOME`" -> "in an empty working directory, which the `HOME`
   environment variable also names"; "`socket()` fails ... and so do `io_uring_setup()` and ..." -> "the `socket`
   system call fails ... and so do the `io_uring_setup` system call and ...".
5. Packages: added "together with the packages these four install as their own dependencies (`llvmlite`,
   `python-dateutil`, `six`, `pytz` and `tzdata`)".
6. Pass/fail: variant 13 ("The task is solved only if ...; meeting only some bounds does not satisfy the task.") ->
   variant 15 "The deliverable must meet every listed bound on each of the six additional datasets; meeting only some
   bounds is insufficient."
7. Tolerance numbers: written from the calibration (below).
The event-count sentence ("17,400 to 21,400 events each, fewer than the largest development dataset") still holds
for the new files (hidden 17,588-20,830; largest development file 23,805) and is unchanged.

### Bench (seed offset 9, not shipped) and the alternatives' run time (the review item)
Agent-image containers, 2 CPUs per fit as in the verifier, the 10-CPU Docker VM fully booked (so slower than idle).
Worst check / v1.0.2 tolerance (0.055 / 0.030 / 0.050) on the six bench files:
- reference (factor level) 0.33-0.72; v1.0.2 model `indep` (three independent levels) 0.79-2.32, fails 4 of 6
  (spectral radius high by up to 0.07: slow co-movement read as cross-excitation, the #392762 reviewer's mechanism).
- Determinism: the reference with 1 and with 2 numba threads gives identical answers and traces (parallel loops are
  over epochs, with pre-drawn random numbers), so calibration fits run single-threaded, several at once.
- Timing on the largest bench file (21,945 events), 2 CPUs: reference 247 s; fine_variant (1500 sweeps) 907 s;
  grid comparator (exact grid Gibbs, 400 sweeps) 1280 s: OVER the 1200-s limit. This is what the v1.0.2 replay hid
  (its README: "715 to 1500 s per file ... graded by replay, so its run time does not enter the verifier").
Fixes (method changes for speed, not tuning to the data; both stay correct):
- grid_comparator.py: 94 % of its time was the grid update of the latent times (about 350 candidate points per action).
  The grid density is now an independence proposal corrected by a Metropolis-Hastings step (pi(new) q(old) /
  (pi(old) q(new)), q piecewise constant between midpoints), so the conditional is sampled exactly whatever the grid,
  and the grid is coarser (15-s coarse spacing, 6 offsets up to 5 s around nearby events, one point per duration-
  histogram edge). 2.5x faster; still structurally different from the reference (grid proposals vs random walks and
  observation-model proposals; log-normal factor laws; 18-bin histogram). Bench: 404-710 s per file (fully booked
  VM), worst check 0.22-0.87.
- fine_variant.py: 1000 sweeps (the reference's number) instead of 1500; it still checks the approximations (finer
  level grid, more proposals). Bench: 759-785 s per file (VM overbooked), 0.33-0.79.
The live verifier runs record the per-dataset run times (run_times.json) of both alternatives.

### Shipped data (pre-registered seeds 51-53 / 4121-4126, generated once, before any fit on them)
Hidden 17,588-20,830 events, development 17,371-23,805 (instruction sentence unchanged). facts.py: every stated
restriction holds; premise_facts.py: every factor of every specification meets corr >= 1 - u/1200 for u >= 30 s
(log-OU at the worst 10-s alignment: shortfall only below 22 s); sd / mean of L_i 0.61-0.77; correlation of the log
levels of two types 0.50-0.71. Calibration realisations: k = 1, 2 of every hidden specification (17,573-23,347
events), edges k = 0-3 (18,954-21,750 events); k0 regenerated byte-identical to the shipped hidden files.
Class edges (solution/evidence/edge_specs.py, seeds 4911-4912): both with sd of L_i exactly 0.9 x mean; edge_1 sharp
kernels, D piled at 300 s, the level mostly common (jump / semi-Markov factors at tau 1200 s); edge_2 slow heavy
kernels, D overlapping the kernel core, the level mostly type-specific (log-OU factors at 1.4 x 1200 kappa, so the
bound holds at every grid alignment from 30 s).
Calibration jobs (dev/task-381775/v2/jobs_*.txt, dock.sh): reference hidden k0-2 + edges k0-3 + development; grid and
fine hidden k0-1 + edges k0-1; controls on the shipped files (naive, iid, busystart, nolevel, indep, smooth 5/15/45).

### Audit of the other tasks for the reviewer's defect (CLAUDE.md: audit every task when a review flags one)
`make_upload --check all` (2026-11-18): the README of #392739, #393492, #393534 and #404460 still says the correct
alternatives were graded by replay (all four REFUSED for it; #404460 never uploaded). None is in the register's
PLATFORM COPY AT RISK list. Not patched here (another session may own them): reported to the author.

### Calibration v2a stopped; v2b estimators (2026-11-18 evening)
The first calibration (v2a; fits kept in dev/task-381775/superseded/v2a_fits/) showed matrix errors up to 0.079-0.080
for BOTH correct methods on the shipped hidden_1 (A[0][2] about 0.63 for 0.55), 0.065-0.070 on hidden_3 k1, and slow
drifts: on hidden_3 k1 and hidden_6 k1 the estimated P(D <= 2) climbed for 600+ sweeps from near 0 and stayed below
the STATED floor 0.25; the type factors' log values wandered (log-sd 1.4-1.5: the C-to-D recentring pushed the whole
offset into the D_i). Changes (v2b), all within the stated model:
1. the stated restriction P(D <= 2) >= 0.25 enforced in the duration M-step (projection of the histogram);
2. a neutral start instead of the naive one: initial duration law with half its mass in [0, 2] s, initial action
   times drawn from the gate rule with that law (the old start put every action 0.5 s before its record with
   P(D <= 2) = 0.007, the "recorded order is causal order" corner);
3. reference: every level factor recentred to mean log 0 each sweep (the profile M-step absorbs the constant).
Same for grid_comparator.py (1, 2; its centred log-normal factor laws already pin the scale) and fine_variant.py
(derived). Effect on the problem files: hidden_6 k1 0.034 -> 0.024, hidden_3 k1 0.065 -> 0.060 (reference) and
0.070 -> 0.038 (comparator); hidden_1 k0 unchanged (0.0795 reference, 0.070 comparator; 0.067 with 2000 sweeps).
Diagnosis of hidden_1 k0 (dev/task-381775/v2/diag/):
- with the TRUE action start times given (mode naive on a copy whose type-2 rows sit at their true starts) the same
  model is off by 0.021 (A[0][2] by 0.012): the level model and the cascade fit are fine on this file;
- started at the TRUE action times (diag/estimate_truestart.py), the chain walks to A[0][2] 0.61 (sweeps 500-1000)
  while P(D <= 2) falls from 0.43 to 0.36: a fixed point of the method on this realisation, not a start effect;
- over 53 fits of both correct methods (v2a hidden, edges, bench) the signed matrix errors scatter around 0 (A[0][2]
  mean +0.007, positive in 58 %), and the two structurally different methods agree file by file (hidden_1 k0 +0.079 /
  +0.079, hidden_3 k1 +0.063 / +0.067): the error is the precision of the recorded data on that realisation
  (information lost to the recording), not a defect of either method.
Consequence: the whole-class tolerance rule must cover it (the shipped file is kept: a graded file is never replaced
after an estimator result), so TOL_A widens to about 0.10 (v1.0.2: 0.055). Full v2b calibration and controls:
jobs_v2bA.txt / jobs_v2bB.txt (102 fits) + the 7 v2b experiment fits.

### v2b calibration and tolerances (2026-11-18 23:17)
102 fits (jobs_v2bA 40, jobs_v2bB 62), none failed; with the 7 reused v2b fits, 58 correct-method fits enter the
rule (reference 18 hidden + 8 edge, grid 12 + 4, fine 12 + 4). Tolerances (calibration_table.txt, apply_tol.py
wrote tests/test_state.py and the instruction's tolerance sentence): TOL_A 0.100 (worst 0.0795, ref hidden_1 k0),
TOL_RHO 0.045 (0.0353, grid edge2 k1), TOL_F 0.085 (0.0645, grid edge1 k1); v1.0.2: 0.055 / 0.030 / 0.050. The edges
set TOL_RHO and TOL_F (hidden specifications alone: 0.035 / 0.065). Instruction change to disclose: the three numbers
in the tolerance sentence (mechanical, from the rule). Control margins (worst check / tolerance per hidden file):
naive 5.38-7.60, busy_start 6.08-8.76, iid_delay 1.21-4.46, nolevel 1.43-3.06, smoothers 1.34-3.09 (all 6 of 6
failed); indep 4 of 6 failed (0.71-1.32; hidden_1 1.02 and hidden_3 1.01 are narrow misses: disclosed in the
README, the common-factor crux is the weaker one); reference 0.12-0.79, independent 0.18-0.70, fine 0.18-0.70. No
science control passes every file, so none became an approximation.

### Final validation v1.1.0 (2026-11-18 23:17 - 2026-11-19 00:25, run_final.sh)
- offline oracle (agent image, --network none, solve.sh): exit 0, 734 s, artifact = solution/estimate.py (sha256).
- five verifier runs on that artifact: reward 1 each, 28/28, one diagnostics.json (sha 9b5bb08ecc6db42c), 110-237 s
  per hidden file (limit 1200).
- correct alternatives graded LIVE in the real verifier (the review item): independent (grid_comparator.py) reward 1,
  28/28, 239-452 s per file, worst 0.0695 / 0.0156 / 0.0298; fine_variant reward 1, 28/28, 284-474 s per file, worst
  0.0697 / 0.0116 / 0.0290. Shipped: alternatives_results.json, logs/<name>/diagnostics.json + run_times.json.
- 32 controls as expected (control_results.json), science controls by replay, the rest live.
- probes: the first run gave the isolation container ISO_CPUSET=8,9 (2 CPUs), so cpu_widen / cpu_thread_widen had no
  CPU to widen to and were not stopped (harness error: the probe needs >= 3 CPUs). run_final.sh fixed (no cpuset for
  the isolation container), probes re-run alone: ALL PASS (both widening paths stopped). The 2-CPU log is kept as
  dev/task-381775/evidence/logs/probes_isocpuset89_superseded.txt and not shipped.
- README placeholders filled from these files (fill script kept in the session scratchpad; values: control_margins.txt,
  calibration_table.txt, validation.txt, alternatives_results.json). make_upload --check 381775: OK.

### REVIEW_CHECKS audit (read-only subagent, 2026-11-19 00:35) and changes
Confirmed: the reviewer's defect is fixed (both alternatives live, rewards 1, run_times < 1200 s, diagnostics
shipped; no text says replayed). Findings acted on:
- B1.8 ("a re-discretisation of the reference is a sensitivity check, and must be called that"): fine_variant is
  exactly that, so it is now called the sensitivity check, and a second genuinely different correct alternative is
  added: solution/evidence/ou_level.py (generated by dev/task-381775/v2/make_ou.py from estimate.py): the level
  factors as Gaussian AR(1) chains of log L (discretised log-OU) on 5-min blocks and a 61-point grid, sigma and a
  from the sampled paths, banded FFBS; the reference's sampler, labels, histogram and M-step. First try on the 60-s,
  41-point grid froze (innovation smaller than a grid step: sigma collapsed to 0.05 in a 40-sweep smoke test); the
  5-min block keeps an innovation about two grid points wide (smoke test: sigma 0.35 / 0.46, dwell 2200 / 2700 s).
  Calibration: jobs_ou.txt (16 fits: hidden k0, k1, edges k0-1), then live grading in the verifier.
- README: development history removed (GPT-6 plug-in remark, "the v1.0 model", the chain-start history); the
  unshipped "true action start times" diagnosis removed from the hidden_1 sentence.
- instruction.md (Claude's minimal corrections, to disclose):
  1. "after each epoch the cluster is drained for 6 hours while another region carries the traffic, and" -> "...
     drained for 6 hours, and" (story clause, #404404 Writing check 1);
  2. "between $ C $ and the type factors, which share one law." -> "between $ C $ and the type factors; the three
     type factors share one law." (ambiguous antecedent);
  3. "independently of all other quantities, including what caused the action," -> "independently of the load
     factors, of every event, including the one that caused the action, and of the other actions' durations,"
     (CLAUDE.md independence wording: exact list, not "everything else");
  4. "with no timeout (persisting alerts page the on-call engineer instead), so" -> "with no timeout, so" (story).
  invariant_ledger.txt quotes updated (items 1 and 8).
- Not changed (reported to the author): the profile edge (instruction allows a within-hour ratio of 1.8, all data
  and edges are cosines <= 1.22; the reference's 24-bin profile does not assume a cosine), the common-factor spread
  >= type-factor spread in every shipped set (reversed at edge_2), the controller/audit-store sentences that carry
  contract content.

### ou_level calibration and live grading; fresh-build check; zip (2026-11-19)
- ou_level fits (jobs_ou.txt, 16, rc 0, 192-281 s each on 2 threads): hidden worst 0.0735 / 0.0193 / 0.0473, edges
  0.0502 / 0.0250 / 0.0494. calibration_table.txt now covers 74 fits (ref 26, grid 16, ou 16, fine 16); the
  tolerances are unchanged (0.100 / 0.045 / 0.085), so the five verifier runs and the controls stay valid.
- ou_level graded LIVE in the verifier image (cpus 4,5): reward 1, 28/28, 108-158 s per hidden file; errors equal its
  calibration k0 fits. alternatives_results.json and logs/ou_level shipped; compare_runs -> validation.txt (prefixed
  by a note on the unshipped raw logs and on the isolation check's zombie count).
- fresh_build_check.sh (ported from #392762): both images rebuilt --no-cache --pull, every distribution and all 7259
  verifier files identical to the validated images; offline oracle on the fresh agent image exit 0 (563 s), artifact
  identical; verifier run on the fresh image reward 1, diagnostics.json identical to determinism/run_1; 8/8 package
  controls as expected (logs/fresh_build/).
- fine_variant.py keeps its "Correct alternative" header line (changing it would change the file the live run graded);
  README, evidence README and run_controls call it the sensitivity check.
- Zip: uploads/task-381775.zip sha256 8a7f6390f729..., 60 files, built and registered (--mark-uploaded 381775 --on
  2026-11-19); no earlier submitted copy was on disk to move aside. --check 381775: OK.
