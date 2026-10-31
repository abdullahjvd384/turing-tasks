# Task #392739 — post-alarm silence in vocal response cascades (PROJECT_LOG)

The platform id #392739 held earlier tasks (homogenization designs killed 2026-10-28; v1/v2 epidemic branching with
tracing-dependent detection, removed as done in commit 4321acf, 2026-10-30). Nothing of the earlier designs (design,
generator, estimator, instruction) is reused; the id is reused for a new task as the author's brief names it (same
situation as #393492 today). The lessons of the earlier designs stay in force (memory `solved-crux-families`,
docs/HARDENING_PRINCIPLES.md: linear branching with known detection is a solved family; homogenization targets too).

## 1. Brief (2026-10-30)

Author's brief: study #393534 (vocal-response-cascades) and build a new task of strongly similar mathematical
structure with a meaningful new challenge (closely related variant or cross-domain adaptation); adversarial
difficulty first; complete task with reference, independent verifier, tests; no model evaluations, no benchmark
credits. instruction.md: the brief asks for a complete task, so Claude drafts it (as for #393534 and #393492) and
lists every sentence below for disclosure; CLAUDE.md says the author writes it, so the author must review, rewrite
or disclose it before upload.

Session start: `make_upload.py --check all` run. Other tasks' open refusals (PLATFORM COPY AT RISK on 381774,
393448, 393474, 393540, 394683 and others; UPLOAD STATUS UNKNOWN entries) were reported, not touched.

## 2. Idea (Phase 1)

Kept from #393534: three-species linear Hawkes responses with the truncated power-law kernel (2 <= c <= 20 s,
0.4 <= gamma <= 0.9, support 600 s), unlabelled co-evoked clusters after exogenous calls (unrestricted law, 2-s
window), the hidden persistent activity level of unstated form; scored on the response matrix, its spectral radius
and the realised response fraction.

New crux: **post-alarm silence (chorus shutdown), an inhibitory effect attached to latent cluster leaders.** A
disturbance is an exogenous call whose stimulus evokes at least one co-evoked call (an alarm event). For
0 < u < 600 s after it, the intensity of every call that is not co-evoked (exogenous calls AND responses, all three
species) is multiplied by psi(u), an unstated non-decreasing recovery function in [0, 1] with psi = 1 beyond 600 s;
overlapping disturbances multiply. Anti-predator silence after alarm calls is documented in birds and anurans
(chorus shutdown). Why it is a crux:
- Every existing method of the family is excitatory: a Hawkes intensity cannot drop below its background, so the
  silence is read as weak responses (lower A) and a lower level; #393534's own reference is a wrong model here.
- The silence also multiplies the responses, so the exposure of the response matrix is
  sum over calls of integral Phi(t_l + s) g(s) ds, not the kernel mass: ignoring it biases A low on every entry.
- Disturbances are latent (which exogenous calls led a cluster is not recorded); the silence factor Phi(t) depends
  on the latent labels non-locally (a leader gaining its first follower silences the next 600 s).
- A mean-field (signed-kernel) Hawkes cannot separate a response kernel from a silence that follows only some calls
  (the leaders): averaged over calls, both are kernels after species-j calls with overlapping lag ranges.
Exact truth: the generating A, its spectral radius, the realised share of response calls (labels).

Candidates considered and not built: duty-cycled / event-triggered recording (killed in #393492: matrix nearly
unbiased); detector masking / dead time (the #393474 / #393448 suppression family: observation-level suppression);
hidden fourth species (latent centres, weakly identified, killed in #393492's log); signed (inhibitory) Hawkes with a
rectified link (fully stated, exact likelihood tractable: HARDENING 1); fast-reply component inside 2 s (removes
#393534's kernel-extrapolation identification; kept as a fallback, not built).

## 3. Kill-fast prototype (`dev/task-392739/proto/`, 2026-10-30)

`sim.py` (#393534's generator + silence: exogenous calls and clusters simulated in time order and thinned by the
current silence factor, then the response branching thinned by the silence factor), `sem_s.py` / `sem_s2.py`
(#393534's stochastic EM + silence on latent disturbances; modes full / heur / exoonly / plain). Three files
p1-p3 (25-31k calls, 2400-3900 disturbances; psi forms exp / ramp / logistic, psi(0+) 0.10-0.25).
Worst |dA| / drho / worst |df|:

| method | p1 | p2 | p3 |
|---|---|---|---|
| v393534 (#393534's reference, no silence) | 0.164 / -0.226 / 0.078 | 0.219 / -0.218 / 0.067 | 0.186 / -0.281 / 0.078 |
| heur (silence on observed fast groups) | 0.111 / -0.154 / 0.071 | 0.165 / -0.146 / 0.062 | 0.116 / -0.155 / 0.073 |
| plain (no clusters, no silence) | 0.105 / +0.057 / 0.244 | 0.067 / -0.033 / 0.192 | 0.271 / -0.006 / 0.387 |
| full (latent disturbances; all-exogenous start) | 0.015 / +0.011 / 0.034 | 0.029 / +0.013 / 0.045 | 0.028 / +0.035 / 0.011 |

Reading: #393534's own reference reads the silence as weak responses (every entry of A low, rho -0.22..-0.28);
silence on observed fast groups dilutes psi (5100 "disturbances" for 3400 true) and stays far off; plain Hawkes
has partly cancelling biases on A / rho (clusters +, silence -) but misses the fractions by 0.14-0.39.

Fraction bias of the full method (+0.03..+0.045 on p1/p2): label diagnostic (`diag_labels.py`, p2 fresh
realisation): 21 % of true alarm calls labelled as responses, mostly because the cluster's leader was labelled a
response; disturbances found 2064 of 2289. Trace over 600 sweeps (`trace_f.py`): the bias falls steadily
(+0.045 -> +0.02) while the disturbance count climbs: slow mixing of the single-site sampler from the
all-exogenous start, not a model bias. Fix: start with the fast groups formed (every call with no call in the
2 s before it leads the calls within 2 s after it); the sampler then removes false followers. From that start:
p1 df within 0.014 (3390 disturbances vs 3367 true), p2 within 0.006 (2416 vs 2413), converged by ~100 sweeps;
the two starts approach the truth from opposite sides.

## 4. Go/no-go (2026-10-30)

GO. Every shortcut misses by 0.07-0.39 on every prototype file; the correct method (cluster start) is within
0.03 on A and 0.015 on f. Design decisions: silence span 600 s stated, psi non-decreasing in (0, 1], the same for
the three species, form unstated (generated: truncated-exponential, ramp and logistic recoveries, psi(0+)
0.05-0.35); disturbances = exogenous calls with >= 1 alarm call (latent); alarm calls not silenced; responses
silenced (A defined with no silence in effect); everything else as #393534 (kernel ranges, alarm window, level
bound), with the record start/end and the level corrections found on #393492 (distribution of L(t) the same at
every t; correlation bound for u >= 30 s) stated from the start.

## 5. Build (2026-10-30/31)

- `tests/generate_data.py`: 9 specifications (dev seeds 51-53, hidden 5101-5106; A, kernels, level forms and alarm
  laws taken over from #393534's specification set, base rates raised by about 1.3x for the silence), alarm
  probability 0.20-0.30, psi forms exp / ramp / logistic with psi(0+) 0.05-0.35 and deficit 79-196 s. Truth: the
  generating A, its spectral radius (rounded to 12 decimals, the #393492 LAPACK fix), the realised response share.
- Spec validation BEFORE the shipped files were fixed: reference on one fresh realisation (seed + 1000) of all
  9 specs (`dev/task-392739/evidence/val.jsonl`): worst |dA| 0.030, |drho| 0.019, |df| 0.011; `exoonly` on the
  hidden specs (hidden_1: 0.132 / -0.184). No specification changed. The shipped files were then generated from the
  pre-registered seeds (offset 0) and are byte-identical to the copy the queues fitted (`draft_gen`).
- `solution/estimate.py` is built from `proto/sem_s2.py` by `proto/make_estimate.py` (modes stripped; cluster start).
- Correct alternatives: `mmpp_comparator.py` (12-state MMPP level, Baum-Welch, persistence bound; 400 sweeps),
  `ar_level_variant.py` (log-AR(1) level, full-grid FFBS), `exact_variant.py` (no cluster cap, 2.0015-s window, psi
  on 30 bins of 20 s, 1-s grid, 41 lag bins, 30-s level steps, 61-point grid, other seed, 400 sweeps).
- Science controls: `control_sem.py` (plain, heur, exoonly, nolevel), `v393534_reference.py` (#393534's reference
  unchanged), `smoother_gpt.py` at widths 1, 3, 15 (2, 6, 30 min).
- Stated restrictions added for identifiability (stated-class edge): silence deficit integral_0^600 (1 - psi) du
  at most 240 s (generated at most 195.6 s, hidden_6); a stimulus evokes at least one alarm call with probability
  at most 0.35 (generated 0.20-0.30). Without them psi near 0 for 600 s and a disturbance after every exogenous call
  would silence nearly the whole record. Class-edge stress: `solution/evidence/edge_specs.py` (psi = 0.02 for
  230 s, deficit 225 s; linear recovery over 600 s; p = 0.35; c = 2 s; level at both bounds), 2 x 2 realisations.
- Queues: `jobs_val.txt` (validation), `jobs_main.txt` (shipped hidden files: reference, 3 alternatives, 8 science
  controls; dev files), `jobs_cal.txt` (reference k = 2, alternatives k = 1, edge fits), 2 workers (RAM).

## 6. instruction.md: drafted by Claude — disclose every sentence (author to review / rewrite)

The whole of `tasks/task-392739/instruction.md` was written by Claude Code, following #393534's accepted structure
(the paragraphs on execution limits, sandbox, packages, pass/fail sentence and the closing line are #393534's
wording with this task's names and numbers). Sentences, in order:
1. Title "Vocal Response Cascades with Alarm Calls and Post-Alarm Silence".
2. Development data paragraph: dataset paths; three bird species, one recorder, classifier, 30 days; no ground truth.
3. File paragraph: `calls.csv` (time, species; seconds since 00:00, sorted, ms resolution; labels 0-2),
   `record.csv` (start 0, end 2592000 in every dataset), every call recorded, no call before start influences.
4. Exogenous paragraph: intensity L_i(t) s_i(t) Phi(t); shape same every day, may differ by species and dataset,
   max/min within any hour <= 1.8 (generated <= 1.703); level form unspecified, may differ, exogenous, independent
   between species, distribution of L_i(t) the same at every t; SD <= 0.9 x mean (generated <= 0.795);
   corr >= 1 - u/1200 for u >= 30 s (facts.txt margins +0.0015..+0.0167).
5. Alarm paragraph: stimulus evokes alarm calls of any species 0.01-2 s after the exogenous call (true times; ms
   rounding clause); law unspecified, may differ between datasets, may depend on the exogenous call's species but
   not on its time, the level or the silence factor; stimuli independent; probability of at least one alarm call
   <= 0.35 (generated 0.20-0.30); definition of a disturbance; the record marks no cause.
6. Silence paragraph: Phi(t) = product of psi(t - t_d) over disturbances within 600 s; psi unspecified, may differ
   between datasets, same for the three species, non-decreasing, 0 < psi <= 1 on (0, 600), deficit <= 240 s
   (generated <= 195.6 s); Phi multiplies every exogenous call and every response; alarm calls not silenced.
7. Response paragraph: linear Hawkes modulated by Phi, kernel Phi(t) A[i][j] g_j; truncated power law on
   [0, 600] s, 2 <= c_j <= 20, 0.4 <= gamma_j <= 0.9; meaning of A (no silence in effect); exogenous and alarm
   calls are not evoked.
8. Deliverable paragraph (#393534 wording).
9. Additional datasets: same format, species, alarm window, 600-s silence span, 30-day recording; 23,800 to
   33,300 calls (generated 23,810-33,229), at most 1.13 x the largest development dataset (33,229 / 29,464 =
   1.128); limits, sandbox, reset, exit status, read-only directories (#393534 wording).
10. Packages (#393534 wording).
11. Accuracy paragraph with the tolerances and the variant-13 sentence; closing line.

Queue incident (2026-10-31 00:01): a `nohup bash chain.sh &` started from the Git Bash tool survived although `ps`
did not show it; with a relaunched copy and the merged 4-worker queue (`jobs_all.txt`, started 23:55 after Docker
Desktop / WSL were stopped to free RAM at the author's request for maximum parallelism), three queues ran the same
jobs at once (one OneDrive "Bad file descriptor" crash, v393534 on hidden_1, rc 1). The two stale chains and their
queues were stopped by PID; only `jobs_all.txt` (main + calibration + edge, 100 jobs, longest first) remains.
Failed records (rc != 0) are ignored by collect_answers.py and calibrate_table.py. Lesson: launch long chains with
the tool's background mode only, and list processes with PowerShell (Win32_Process), not Git Bash `ps`.

## 7. Calibration, controls, final validation (2026-10-31)

- Queue: 100 jobs (`jobs_all.txt`, main + calibration + edge, 4 workers after Docker Desktop / WSL were stopped to
  free RAM; author asked for maximum parallelism). All succeeded (the one failed record is the duplicate-queue crash
  of section 5, re-run in the queue).
- 54 calibration fits (reference 18: shipped + k = 1, 2; comparator, AR-level, exact variant 12 each: shipped +
  k = 1). Worst: reference 0.034 / 0.022 / 0.017; comparator 0.038 / 0.016 / 0.013; exact 0.036 / 0.025 / 0.017;
  AR-level 0.0484 / 0.0382 / 0.0249 (sets all three tolerances, as on #393492). TOL_A = 0.065, TOL_RHO = 0.050,
  TOL_F = 0.035 (1.25 x worst, 0.005 grid; rule and methods fixed before the results). Class edge (4 fits):
  0.037 / 0.027 / 0.010.
- Margins (worst check / tolerance per hidden file, control_margins.txt): plain 3.5-11.2, v393534 3.3-5.8, exoonly
  2.3-5.6, heur 1.13-3.7, smoothers 3.3-11.3 (all 6/6); nolevel fails 5/6 (1.57-2.01; passes hidden_6 at 0.89).
- Verifier image (`run_parallel_validation.sh`: O, then D1/D2 + two control streams, D3/D4 + probes, D5): all 30
  controls as expected (`control_results.json`); offline oracle exit 0, 291 s, artifact sha256 = solution;
  five verifier runs reward 1, 27/27, 556-813 s per run, byte-identical diagnostics.json (8fe2a3b5...); in-image
  errors at most 0.029 / 0.019 / 0.013; fault probes leave reward 0; isolation ALL PASS; regeneration identical
  (ground_truth sha256 8e7047e1...).
- `make_upload.py --check 392739`: OK. Zip `uploads/task-392739.zip` (56 files, 1.32 MB), `--mark-not-uploaded`
  (the register still records the earlier, finished #392739 platform copy; it is replaced at upload).
- Not run (author's decision): blind / model trials. Not run (time): local Harbor runs, profile scans.

## 8. Author actions and open risks

1. Review instruction.md (drafted by Claude; every sentence in section 6) and disclose it, or rewrite it.
2. Upload `uploads/task-392739.zip`, then immediately `python tools/make_upload.py --mark-uploaded 392739`.
3. Open risks: no trials (difficulty against the roster models unproven); the level crux is the weaker one
   (`nolevel` passes hidden_6 at 0.89, fails the other five); `heur` fails hidden_4 by only 1.13x (2.2-3.7x on
   the others); tolerances are set by the AR-level alternative (0.065 on a matrix entry), wider than #393534's.
   README is longer (206 lines) than the 40-90 of EVIDENCE_BUDGET because of the 31-row controls table (as #393534).

## 9. Platform result (2026-10-31)

Uploaded v1.0.0 (zip sha256 b5e73a9d47ba, recorded with `--mark-uploaded 392739`). Author report: every platform
check passed and neither model (`openai/gpt-6-sol`, `anthropic/claude-opus-5-5`) solved the task in pass5. No
further change planned. The instruction disclosure (section 6) still applies.
