# Task #392708 — storage-selected call records (PROJECT_LOG)

The platform id #392708 held an earlier task (spike-train-coupling-inference, #381730 ported to neuroscience; removed
as done in commit ade2fb7, 2026-10-31). Nothing of that design (design, generator, estimator, instruction) is reused;
the id is reused for a new task because the author's brief names it (same situation as #393492 and #392739).

## 1. Brief (2026-10-31)

Author's brief: study #393534 (vocal-response-cascades) and build a new task of strongly similar mathematical
structure with a meaningful new challenge (closely related variant or cross-domain adaptation); adversarial
difficulty first; complete task with reference, independent verifier, tests; no model evaluations, no benchmark
credits. The author asked to be told when CPU cores are needed (another session's jobs hold all four cores).
instruction.md: the brief asks for a complete task, so Claude drafts it (as for #393534, #393492, #392739) and
lists every sentence for disclosure; CLAUDE.md says the author writes it, so the author must review, rewrite or
disclose it before upload.

Session start: `make_upload.py --check all` run. Other tasks' open refusals (PLATFORM COPY AT RISK: 381774, 392739,
393448, 393474, 393540, 394683; UPLOAD STATUS UNKNOWN: 15 tasks; several ZIP STALE) reported, not touched.

## 2. Idea (Phase 1)

Kept from #393534: three-species linear Hawkes responses (truncated power law, 2 <= c <= 20 s, 0.4 <= gamma <= 0.9,
support 600 s), unlabelled co-evoked clusters after exogenous calls (unrestricted law, 2-s window), the hidden
persistent activity level of unstated form; scored on the response matrix, its spectral radius and the realised
response fraction.

Siblings already built from #393534 (not repeated): #393492 (fast bursts after every primary with cause
inheritance), #392739 (post-alarm silence on latent disturbances). Ideas killed in their logs are not re-tried
(duty-cycled recording, unlogged masking, detector dead time, hidden fourth species, classifier confusion, signed
Hawkes, triggered windows with an observed trigger).

New crux: **storage-selected recording, missing not at random.** A storage-limited recorder runs its detector
continuously but keeps a 5-minute segment only if the detector counted at least `K` calls in it; every other
segment is overwritten. The stored segments are complete. Discarded calls still evoke responses (in stored
segments up to 600 s later). Why it is a crux:
- The retention of a segment depends on that segment's own content, so for the discarded segments the
  missingness depends on the missing data (MNAR; Rubin 1976). Treating the gaps as missing at random is wrong.
- Stored segments over-represent cascades (a segment with a cascade passes the threshold more easily): the
  stored record is tilted toward clustering, so any fit that ignores the discarded segments' constraint reads the
  tilt as stronger responses.
- Treating the stored stretches as the whole record (empty history at each stretch start) loses the parents of
  the first calls of every stretch (fraction low), and keeps the tilt.
- The exact observed-data likelihood integrates over the discarded segments' content subject to "fewer than K
  calls", with the level, the clusters and the cascades inside; no closed form: data augmentation with the
  constraint inside the stochastic EM (Metropolis-Hastings for the calls the imputed content evokes later).
Exact truth: the generating A, its spectral radius, the realised share of response calls among the stored calls.

## 3. Kill-fast prototype (`dev/task-392708/proto/`, 2026-10-31)

`sim.py` (#393534's generator imported unchanged + the storage rule; `K` per file = smallest threshold keeping at
most a target share of segments), `fit.py` (#393534's reference with modes `win` / `mar` / `full`).
Prototype files (complete record 64-87k calls, stored 49-61k):

| file | base | K | segments kept | stored calls | rho | f stored (all calls) |
|---|---|---|---|---|---|---|
| p1 | #393534 hidden_1, rates x2 | 8 | 43 % | 60,363 of 73,899 | 0.454 | 0.45-0.51 (0.42-0.48) |
| p2 | hidden_2, rates x2, log-OU sd 0.40 | 8 | 36 % | 49,236 of 63,546 | 0.577 | 0.58-0.63 (0.55-0.60) |
| p3 | hidden_6, rates x2, semi-Markov sd 0.35 | 13 | 32 % | 60,929 of 86,566 | 0.450 | 0.46-0.49 (0.44-0.46) |

Smoke test (p1, `full`, 4 sweeps): runs; 2,637 of 4,915 discarded segments imputed in the first sweep.

Round 1 (300 sweeps each, 4 parallel workers after the author freed all cores; 2.5-9 min per fit). Errors against the
truth (max |A error| / rho error / response-fraction errors per species):

| file | `full` (constrained augmentation + MH) | `win` (stored stretches only) | `mar` (gaps imputed, no constraint) |
|---|---|---|---|
| p1 | 0.005 / -0.001 / +0.000..-0.003 | 0.010 / -0.015 / -0.042..-0.054 | 0.024 / -0.032 / -0.042..-0.058 |
| p2 | 0.013 / -0.009 / -0.008..-0.013 | 0.035 / +0.008 / -0.046..-0.070 | 0.043 / -0.044 / -0.048..-0.081 |
| p3 | 0.017 / +0.000 / +0.003..-0.008 | 0.020 / -0.018 / -0.056..-0.062 | 0.022 / -0.021 / -0.038..-0.046 |

The bias sits in the response fraction (both shortcuts low by 0.04-0.08: `win` cannot attribute the first calls of a
stretch to their discarded parents, `mar` fills the gaps at the unconditional rate, 1.6-1.8x the true call count, and
reads the extra parents as a higher exogenous level, lowering A); `full` is within 0.013. The expected upward tilt of
A under `win` is small (rho -0.018..+0.008).

Round 2 (same files): stronger shortcuts and the identifiability check.

| file | `cnomh` (constraint, no MH correction) | `winint` (win, fraction from calls with a full 600-s stored history) | `full` from an opposite start (A0 0.25, c0 15, gamma0 0.45) |
|---|---|---|---|
| p1 | 0.007 / -0.008 / -0.007..-0.010 | 0.010 / -0.015 / -0.020..-0.046 | 0.004 / +0.000 / -0.002..+0.001 |
| p2 | 0.021 / -0.014 / -0.011..-0.021 | 0.035 / +0.008 / -0.012..-0.046 | 0.019 / -0.009 / -0.007..-0.018 |
| p3 | 0.018 / -0.011 / -0.006..-0.019 | 0.020 / -0.018 / -0.035..-0.048 | 0.015 / -0.002 / +0.001..-0.010 |

Findings: the two starts of `full` agree (fraction within 0.006, rho within 0.002): no nuisance trade-off. `winint`
stays biased (the interior calls are a minority and their history is still the tilted stored record). `cnomh` is
within 0.021 everywhere: the storage constraint carries the correction, the MH consistency step adds little. So
the crux is "the discarded segments hold calls, fewer than K each, and they keep evoking responses": a correct
alternative may skip the MH step. With a tolerance near 0.03 the `win` / `mar` margins on the fraction are only
1.5-2.7x; round 3 tests storage rules that widen them (2-min segments keep 35 %; 5-min segments keep 25 %).

Round 3 (same complete realisations, other storage rules; `win` / `cnomh` / `full`):

| file | storage | `full` A / rho / f | `cnomh` | `win` f |
|---|---|---|---|---|
| q1 | 2-min, keep 34 % (K 4) | 0.010 / -0.010 / -0.009 | 0.014 / -0.019 / -0.018 | -0.089..-0.106 |
| q2 | 2-min, keep 28 % (K 4) | 0.035 / -0.029 / -0.029 | 0.035 / -0.031 / -0.028 | -0.092..-0.133 |
| q3 | 2-min, keep 33 % (K 5) | 0.012 / +0.000 / -0.006 | 0.023 / -0.016 / -0.017 | -0.075..-0.079 |
| r1 | 5-min, keep 23 % (K 14) | 0.009 / -0.007 / -0.011 | 0.015 / -0.019 / -0.025 | -0.055..-0.074 |
| r2 | 5-min, keep 23 % (K 12) | 0.019 / -0.010 / -0.018 | 0.027 / -0.023 / -0.027 | -0.059..-0.078 |
| r3 | 5-min, keep 25 % (K 16) | 0.022 / -0.015 / -0.018 | 0.019 / -0.016 / -0.026 | -0.065..-0.069 |

2-min segments enlarge the `win` bias but degrade the correct method (q2: 0.035) and its runtime (up to 510 s under
4-way load); keeping 25 % of 5-min segments gains nothing over round 1.

## 4. Go/no-go (2026-10-31): GO

Storage rule of round 1 (240-300-s segments, 28-43 % stored). Correct method (constrained augmentation, with or
without MH) within 0.021 on every prototype file, two starts agree; the crux shortcuts `win`, `mar`, `winint`
miss the response fraction by 0.046-0.081 (2-4x a tolerance near 0.02-0.025). The MH step is a refinement: the
no-MH variant is shipped as a correct alternative (`nomh`), so the crux is the constrained latent content of the
overwritten segments, not the MH algebra. Design kept from #393534 (cluster crux, level crux) so the combined
method is long; the new crux is the default attractor (fit the stored data as the record, or fill the gaps at
the unconditional rate), invisible to a self-check that refits its own simulation without the storage rule.

## 5. Build (2026-10-31)

- `tests/generate_data.py`: #393534's complete-process generator (own accepted task) with new specifications
  (rates about 2x, level log-sd 0.45-0.60, tau >= 2000 for jump/semi-Markov), plus the storage rule.
  Pre-registered seeds 70801-70803 (dev), 70811-70816 (hidden); `kmin` fixed per specification on a pilot
  realisation with seed + 500 (never shipped; `dev/task-392708/gen/pilot_kmin.py`): 8, 6, 12 / 8, 8, 8, 10, 7, 14.
- Shipped files: stored calls 39,854-56,270 (dev), 35,423-60,050 (hidden), 66-82 % of each complete record;
  29-43 % of segments stored; overwritten segments hold 1.8-4.7 calls on average.
- `solution/estimate.py`: the prototype's `full` mode, cleaned (300 sweeps). Alternatives: `nomh_variant.py`,
  `ar_level_variant.py` (#393534's AR level sampler on the new reference). Science controls:
  `science_controls.py` (win, winint, mar, nolevel, nocoev via `control_fit.py` / patches of the reference),
  `smoother_gpt.py` (overwritten runs passed as outages: the smoother's own gap handling).
- Verifier copied from `dev/shared/verifier_template/`; names, file list (calls / segments / storage) changed.
- instruction.md drafted by Claude (every sentence to be disclosed; see section 7).

## 6. Calibration and science controls (2026-10-31)

Calibration (`solution/evidence/calibration_table.txt`): 45 fits, no failures. Reference: 6 shipped hidden files,
k = 1, 2 replicates, 3 dev files (worst 0.0233 / 0.0177 / 0.0245, all on hidden_2's specification: strong
self-response with c = 2.5 s for species 0 puts many responses inside the 2-s co-evoked window, the #393534 cluster
confound; consistent negative bias). nomh and ar_level on shipped + k = 1 (worst 0.0279 / 0.0262 / 0.0298 and
0.0283 / 0.0165 / 0.0285). Tolerances from all three: TOL_A 0.040, TOL_RHO 0.035, TOL_F 0.040 (exact arithmetic in
the table). Fit times under 4-5 concurrent fits: up to 650 s (reference), 699 s (nomh); solo times measured in the
verifier image (section 7).

Science controls on the shipped hidden files (worst |A| / |rho| / |f| error per file 1..6):

| control | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| win | .012/.012/.055 | .016/.008/.072 | .009/.004/.066 | .013/.000/.030 | .031/.025/.123 | .012/.002/.052 |
| winint | .012/.012/.037 | .016/.008/.050 | .009/.004/.043 | .013/.000/.026 | .031/.025/.104 | .012/.002/.035 |
| mar | .014/.019/.047 | .042/.043/.073 | .018/.028/.059 | .009/.001/.025 | .036/.033/.110 | .013/.004/.034 |
| nolevel | .059/.057/.060 | .026/.014/.029 | .052/.031/.054 | .066/.064/.074 | .060/.054/.074 | .016/.023/.022 |
| nocoev | .159/.163/.226 | .074/.072/.161 | .306/.079/.552 | .305/.315/.403 | .050/.075/.133 | .304/.168/.248 |
| smoother (auto = 6 min) | .190/.183/.197 | .138/.127/.159 | .338/.100/.535 | .367/.360/.389 | .070/.078/.073 | .332/.195/.212 |
| smoother 30 min | .193/.189/.202 | .145/.139/.169 | .339/.106/.540 | .369/.364/.392 | .086/.090/.092 | .333/.199/.216 |

Inside the tolerances on some files (recorded per HARDENING / TASK_DESIGN_PROMPT): win on hidden_4 (weak responses,
rho 0.25: few stored calls have an overwritten parent); winint on hidden_1, 4, 6 (hidden_6 at 0.035); mar on
hidden_4, 6; nolevel on hidden_2, 6. Every crux shortcut fails on 3-5 files and by 2.6-3.1x TOL_F on hidden_5 (the
file with the fewest stored segments and 240-s segments). The smoother's diagnostic chose width 3 (6 min) on every
file, so `smoother_auto` equals `smoother_s3`.

## 7. Validation in the real images (2026-10-31, `dev/task-392708/evidence/logs/final/`)

Images `sel392708-agent:local` / `sel392708-verifier:local` (unique tags; other sessions use grid-*). Two streams
(the 2 GB VM rule); determinism runs split 1-3 (stream A) and 4-5 (stream D after B) to save an hour.
- Offline oracle (agent image, `--network none`, solve.sh): exit 0, 1109 s for the three development files with
  6-8 other processes on the laptop.
- Stream B: 29 controls as expected (first pass, before the `independent` comparator existed); fault probes
  (collection error, 20-s backstop, SIGTERM, SIGKILL) all leave reward.txt = 0; exit-path isolation ALL PASS;
  regeneration in the verifier image byte-identical (hidden files, ground_truth.json, development files).
- Class edges (`edge_stress.txt`): worst 0.016 / 0.006 / 0.012, at most 0.41 x the tolerances.
- `make_upload.py --check 392708` (early run) asked for a structurally independent comparator row; added
  `comparator.py` (12-state MMPP level by Baum-Welch + no-MH augmentation). First fits: within the tolerances on the
  shipped files, but 0.0389 on hidden_5's fraction (TOL_F 0.040): the two approximations stack. Testing a version
  that keeps the reference's MH step (differs in the level model only, as #393534's comparator).
- Shipped comparator = the MH-keeping version (`comparator.py` patches `estimate.py`: MMPP level, seed 1). Over the
  12 calibration files (6 shipped + one fresh realisation each): worst 0.0263 / 0.0236 / 0.0288, inside the
  45-fit worst errors, so the tolerances did not change. The no-MH comparator stays in `calib/results.jsonl` as
  `independent_nomh` and in `calibration_table.txt` as a variant outside the rule (it stacks two approximations).
- A docstring edit to `tests/test_state.py` after the verifier image was built was reverted: the shipped
  `test_state.py` (8f73be77...), `test.sh` (a5b48d40...) and `generate_data.py` (8e8692be...) equal the image copies.
- Determinism: five verifier runs on the oracle artifact (4725a6f1...): reward 1 each, 792-2480 s per run (two
  streams in parallel), identical CTRF outcomes (7 tests passed), byte-identical `diagnostics.json` (7c56f85d...).
  Oracle errors on the hidden files at most 0.022 / 0.019 / 0.019. `solution/evidence/validation.txt`.
- Final control re-grade (`run_C.sh`, existing verifier image, final controls.py incl. `independent`): every
  control as expected (`solution/evidence/control_results.json`, `logs/final/controls.log`).
- Run time in the agent image (2 CPUs, one other container running): hidden_6 340 s, hidden_2 227 s, hidden_1
  (largest, 60,050 calls, alone) 194 s; all 30 estimator runs of the determinism runs within 600 s.

## 8. Upload status and disclosure (2026-10-31)

- Not run (author's decision): blind / model trials. Difficulty against the roster models is unproven; the brief
  forbids model evaluations.
- instruction.md was drafted entirely by Claude (every sentence): title, data-file paragraph, storage rule, the
  three-cause model (level class with the SD and correlation bounds, co-evoked window, Hawkes kernel family), output
  contract, execution contract, sandbox sentence, package list, tolerance sentence, variant-13 sentence and the last
  line. The author must review it and disclose this before upload.
- Honest risks: the shortcut controls `win`, `winint`, `mar` land inside the tolerances on 1, 3 and 2 of the six
  hidden files (they fail the task); `nolevel` is inside on hidden_2 and hidden_6.
- Zip built with `python tools/make_upload.py 392708`; not uploaded (`--mark-not-uploaded 392708`).

## 9. Auto review 2026-10-31: FAIL "tests - Correctness, Coverage, and Determinism" (paused mid-fix)

Finding: the instruction states 2 CPUs / 4096 MB / 10240 MB per run, but `_run` enforced none of them.
Fix in progress (`tests/test_state.py`, not yet committed; pre-fix copy in the session scratchpad):
`_sandbox` preexec (pin to 2 CPUs, RLIMIT_FSIZE 10240 MB hard, oom_score_adj 1000, no-network filter);
`_Limits` watchdog in `_run` (CPU time over 5-s windows <= 2 x window + 0.5 s, counted only while observed;
PSS of all runner processes via the ACCOUNTING helper run as the runner; runner-owned bytes under WRITABLE
dirs + deleted-open files); new `test_run_limits` (28 checks instead of 27). `isolation_check.py` gained
cpu_widen / cpu_pinned / memory / disk / disk_deleted paths (limits patched to 200 MB / 100 MB).
Last isolation run (before the CPU-accounting fix): every limit path stopped as intended; cpu_pinned was a
false alarm (pre-observation CPU charged), fixed by the `self.first` baseline, NOT yet re-tested.
Resume steps: (1) `bash dev/task-392708/evidence/run_iso.sh` in WSL -> ALL PASS; (2) rebuild images, rerun
final_validation A (oracle + det 1-3), B (controls, probes, isolation, regeneration), D (det 4-5);
(3) README: Verification paragraph on the limits, "27 checks" -> 28, regenerate the controls table;
(4) port the fix to dev/shared/verifier_template and audit every other task (same gap in all);
(5) make_upload --check, build the zip, commit.

## 10. v1.1.0 (2026-11-01): per-run limits enforced, final validation rerun

- `tests/test_state.py`: limit block synced with `dev/shared/verifier_template` (ported there by the #394683
  session, commit bf5284a): `_sandbox` now calls `prctl(PR_SET_DUMPABLE, 1)` before writing `oom_score_adj`
  (without it the write fails after the uid switch and `test_run_limits` exits 3); the ACCOUNTING helper writes
  to an unnamed root-owned file instead of a pipe. 28 checks (new `test_run_limits`).
- `isolation_check.py`: also runs the verifier's own `LIMITS_PROBE` through `_probe`. ALL PASS (cpu_widen stopped,
  cpu_pinned keeps its output, memory / disk / disk_deleted stopped, limits probe exit 0).
- Final validation rerun on the final images (logs `dev/task-392708/evidence/logs/final/`, pre-fix logs in
  `prelimits/`): offline oracle exit 0 (559 s, artifact sha256 4725a6f1 = solution/estimate.py); five verifier runs
  reward 1, 28/28, 825-983 s, identical CTRF outcomes and byte-identical diagnostics.json (7c56f85d); all 30
  controls as expected (same failed-check counts as v1.0.0, out of 28); fault probes reward 0; regeneration identical.
- `final_validation.sh`: log directories from an earlier run are root-owned (0700); `fresh()` now deletes them
  through a root container (the rerun's stale det/probe directories were overwritten by the verifier itself and
  checked fresh by timestamp; det_2/3/5 were deleted before use).
- README: Verification paragraph states how each cap is enforced; backstop sum includes the 300-s limits probe
  (4320 s < 4800 s); validation numbers and controls table regenerated (28 checks). task.toml version 1.1.0.
- `tools/make_upload.py` now refuses any task whose instruction states the caps without `_sandbox` / `_Limits` /
  `test_run_limits` in `tests/test_state.py` (every other task is flagged: see the session report).
- Register: v1.0.0 zip recorded as uploaded on 2026-10-31 (the auto review was on that copy).
- Instruction unchanged (the caps were already stated). Not run (author's decision): blind / model trials.
- Upload: the rebuilt zip, then `python tools/make_upload.py --mark-uploaded 392708`; ask for a rework of the
  2026-10-31 copy.

## 11. Platform Run Checks refusal: re-skin of #393534 (2026-11-02)

Submitting v1.1.0 failed Run Checks: "instruction.md is 99% similar to task 393534; solution code is 88% similar to
task 393534 ... this task may duplicate or re-skin it." The author was penalised. Do NOT upload `uploads/task-392708.zip`
(it is refused by `make_upload.py` now). The only new idea is the storage-limited recorder; the model, scored
quantities, most of the instruction and the start of the estimator are #393534's. Options given to the author:
rebuild the ID as a genuinely different problem (keep only the storage-selection idea, if any) or reuse the ID slot
for a new idea. Repo-wide rule added (CLAUDE.md, REVIEW_CHECKS A7, TASK_DESIGN_PROMPT, `tools/similarity.py`,
`make_upload.py` refusal above 50 %). Waiting for the author's choice.
