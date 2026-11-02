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
