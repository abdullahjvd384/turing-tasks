# Task #393445 — PROJECT_LOG (new task, 2026-11-10)

The platform id #393445 held two earlier tasks: theatre-alarm-cascades-clock-offsets (removed as done, b1bb004) and
salience-latency-cascades (uploaded 2026-11-10, deleted by the author the same evening, 751fa83). Nothing of either
design is reused; the id is reused for a new task as the author's brief names it.

instruction.md: drafted by Claude at the author's request; every sentence is listed in section 7 for disclosure.

## 1. Brief (2026-11-10)

Author's brief: study #393492 (trade-burst-reflexivity) and build a new, strongly similar task with a meaningful new
mathematical challenge ("closely related variant": keep the structure and workflow, change instance /
parameterisation / constraints / data). #404460 (hot-potato-reflexivity, approved) was built from #393492 the same
way. No model evaluations, no benchmark credits; do not claim models fail without evidence; do not touch unrelated
work. Pull the latest main first.

Session start:
- `git fetch` + fast-forward to origin/main (6 commits). Four files had uncommitted edits of another session
  (CLAUDE.md, docs/LESSONS_LEARNED.md, docs/REVIEW_CHECKS.md, tools/make_upload.py): stashed, fast-forwarded,
  restored. One conflict (LESSONS_LEARNED.md: the upstream #404444 sections and the local "variant 13 retired"
  section, both new at the end of the file) resolved by keeping both; nothing staged, the other session's edits are
  intact as unstaged changes.
- `make_upload.py --check all`: refusals belong to other tasks (404444, 404460, 404488, 404499, 404510 REFUSED;
  PLATFORM COPY AT RISK 392708, 393448, 394683). Reported to the author, not touched.
- Machine: another session (#393448) runs 10 CPU-bound fits; free RAM 0.4-0.8 GB of 7.9 GB. This session runs at
  most one fit at a time until that load ends.

## 2. Idea (Phase 1)

Excluded as used on this family (survey of every task README, 2026-11-10): bursts with cause inheritance
(#393492), split-order plans 30-300 s apart (#394683; hence no chained bursts), latent notionals / impact
(#392708), inherited burst propensity and the generation growth factor (#404460), level-modulated responsiveness
(#404444), shared level (#390027), clock offsets (old #393445), unrecorded types (#381774), coarsened / binned /
polled times (#392869, #404499, #393406), sampled logging (#393540), silence / lockout (#392739, #393448),
per-call salience (#393474, #404488), finite pools (#404404), aftershock incompleteness (#404510). Killed earlier:
duty cycles, masking, Neyman-Scott centres, classifier confusion, duplicates, publication batching, 1-s timestamps,
inhibitory effects, generation-dependent productivity. Argued and dropped here: role- or size-dependent
productivity (counting estimators of a per-trade average stay unbiased), functional traps other than #404460's
(plug-in from a correct fit is correct), simultaneous / unordered burst legs (bias negligible).

Chosen: **latency-bound fast reactions inside the burst window.** In #393492 the stated kernel has c >= 2 s, so
evocation is smooth on the 2-s burst window and the window's excess is all bursts; that idealisation is what
separates the two mechanisms. Here, as on real venues, market makers hedge a fill within 20-500 ms (Budish et al.
2015 latency races; cross-instrument hedging): every trade, whatever its role, also evokes FAST decisions with a
delay from one unspecified law on [0.02, 0.5] s, besides the slow power-law reactions. Fast reactions are separate
decisions (endogenous, parent = the trade; they can be bursts and evoke), burst legs belong to the decision (cause
inherited). After a primary trade the two are confounded on the same lags and instruments. They separate only
through the role asymmetry: a later trade of a burst evokes fast reactions exactly like a primary trade but never
leads legs, and legs need a primary within 2 s while fast reactions follow any trade.
Default attractors: everything fast after a primary is a leg (#393492's own model; fast reactions of exogenous
trades then become exogenous legs: f low, A misattributed), everything fast is a reaction (flexible Hawkes kernel,
no bursts: A inflated), Filimonov-Sornette aggregation within 2 s (merges hedges into decisions).
Scored (tentative): trade-level A = (I + M)(Bs + Bf), rho(A), realised endogenous fraction, and the fast share of
evoked decisions per parent instrument.

## 3. Kill-fast bench (`dev/task-393445/proto/`, 2026-11-10)

`gen.py` (bench specs b1-b4, seeds 11-14; 28 days; two-harmonic daily shape; asymmetric burst-instrument matrices;
fast laws lognormal / uniform / gamma on [0.02, 0.5] s; fast share 0.29-0.63 of evoked decisions; 32-48k trades),
`ref.py` (stochastic EM with roles exogenous / leg / slow-evoked / fast-evoked; `--mode nofast`), `evalb.py`.
Control: #393492's `solution/estimate.py` unchanged (`v393492`). Queue `run_bench.sh` (one worker).

Bench 1 (2026-11-10 evening, one worker, 100-190 s per fit under the other session's load). Worst errors per file
(max|dA| / drho / max|df| / max|d fast share|):

| method | b1 | b2 | b3 | b4 |
|---|---|---|---|---|
| reference (leg histogram 8 bins) | .019/+.004/.002/.037 | .019/+.017/.016/.015 | .015/+.001/.011/.026 | .019/+.006/.006/.046 |
| v393492 (#393492's estimate.py unchanged) | .069/-.062/.072/- | .061/-.045/.064/- | .060/-.074/.081/- | .093/-.118/.136/- |

#393492's reference reads the fast reactions as legs: rho low by 0.05-0.12, fractions low by 0.06-0.14 (fast
reactions of exogenous trades become exogenous legs), on every file. The reference recovers A, rho and f within
0.02; the fast share was high on b1 / b4 (diagonal Bf +0.014): the 0.25-s leg-delay bins could not follow the
exponential leg-delay density near 0 and the 0.04-s fast histogram absorbed the shape error (a resolution artefact,
not identification). Fix: leg histogram 40 bins of 0.05 s. Bench 2: reference again + crux-isolation controls
(`ref_modes.py`: nolegs = flexible kernel without bursts, noasym = legs may lead legs, legnofast = later trades do
not evoke fast reactions) on b1 / b4.

Bench 2 (leg histogram 40 bins; same files):

| method | b1 | b2 | b3 | b4 |
|---|---|---|---|---|
| reference | .017/+.002/.004/.029 | .017/+.018/.019/.018 | .011/-.003/.014/.006 | .017/+.003/.009/.044 |
| nolegs (flexible kernel, no bursts) | .177/+.111/.112/.173 | | | .287/+.198/.217/.052 |
| noasym (legs may lead legs) | .118/+.061/.062/.163 | | | .200/+.131/.139/.164 |
| legnofast (legs evoke no fast reactions) | .052/-.055/.065/.364 | | | .095/-.117/.132/.607 |

Every crux-omitting variant fails by a wide margin; noasym and legnofast show that the role asymmetry is the
identifying information. Replicates (fresh realisations, offset 1) of b1 / b4: max|dA| .027 / .015, max|df|
.009 / .008, fast share within .011 / .014, diagonal Bf within .006: the +0.014 diagonal excess of bench 1 was
sampling noise. GO.

## 4. Physical premise review (check 10, read-only subagent, 2026-11-10) and fixes

Verdict on the first draft: FAIL as drafted / PASS WITH FIXES. Main finding (accepted): the power-law channel,
told as "slow strategic reactions", had its density maximum at delay 0 (0.1-0.4 % of its reactions below 20 ms,
3-10 % inside the fast window): a mechanism without latency (the #393545 failure). Other findings: full-day
peak-to-trough of the daily shape 1.8-10.3 against a cited x2; "triangular arbitrage" impossible with three
pairs on one quote asset; several citations misattributed (Makarov-Schoar for trade counts, Lillo et al. for
sub-second bursts, Menkveld for instant hedging); table numbers off; missing rows; hidden_6 a pure one-way cycle.
Fixes (generator, before any shipped data):
1. every reaction has a 20-ms latency floor: power-law delays from the shifted truncated Lomax on [0.02, 600] s
   (story: power-law reactions of algorithms and humans, milliseconds to minutes); 2.7-9.2 % of them still fall
   inside 0.5 s, 10-27 % inside 2 s, so the confound survives;
2. daily shape amplitudes 0.20-0.40 / 0.05-0.10, peaks 13-17 h: full-day peak/trough 1.9-2.6, within any hour
   <= 1.19;
3. story: legs are child orders and basket / pairs legs; the record lists aggregated taker orders; same-instrument
   fast reactions are quote matching;
4. hidden_6: one-way lead-lag cycle on top of a 0.09 diagonal;
5. table rewritten with --facts numbers and better-matched citations (Brauneis et al. 2021, Rambaldi et al. 2015,
   Hasbrouck and Saar 2013, Huth and Abergel 2014, CCXT latency measurement); idealisations listed.
`dev/task-393445/premise_table.txt` (v2). Final reference `solution/estimate.py` = prototype + floor + 1-ms
rounding margins on both windows. Spec validation queued: reference and v393492 on k = 1 of every hidden spec.

## 5. Spec validation, shipped files, calibration rule (2026-11-10/11)

Spec validation BEFORE any shipped file (fresh realisations k = 1, seed + 1000, of every hidden spec; reference
and #393492's estimate.py; `dev/task-393445/val/out`, `evidence/evalv.py`):

| file | reference max|dA| / drho / max|df| / max|ds| | v393492 max|dA| / drho / max|df| |
|---|---|---|
| hidden_1 k1 | .019 / +.016 / .014 / .021 | .058 / -.059 / .072 |
| hidden_2 k1 | .013 / -.013 / .009 / .015 | .073 / -.072 / .072 |
| hidden_3 k1 | .016 / -.001 / .002 / .015 | .054 / -.074 / .083 |
| hidden_4 k1 | .034 / +.005 / .017 / .031 | .101 / -.144 / .143 |
| hidden_5 k1 | .023 / +.007 / .007 / .056 | .089 / -.084 / .097 |
| hidden_6 k1 | .016 / -.008 / .007 / .006 | .040 / -.047 / .050 |

No specification changed. Shipped files then generated from the pre-registered seeds (offset 0) and kept:
development 32,046-42,203 trades, hidden 32,360-44,009 (1.043 x the largest development dataset).

Calibration rule (fixed before any calibration result): correct methods = the reference on k = 0, 1, 2, 3 of every
hidden specification (24 fits) and the two correct alternatives (`comparator.py`, `exact_variant.py`) on k = 0, 1
(24 fits); each tolerance = the smallest multiple of 0.005 that is at least 1.25 x the worst absolute error of these
48 fits. Queue `evidence/jobs_cal.txt` (one worker: the laptop is loaded by other sessions).

## 6. Build (2026-11-11)

- `tests/`: verifier ported from `dev/shared/verifier_template/` (current: atomic reward publish, runtime gate with
  final limits check, one CTRF record per check via `_DatasetChecks`), data files `trades.csv` / `record.csv`, output
  contract `branching_matrix` (3 x 3), `endogenous_fraction` (3), `fast_share` (3) with Decimal parsing and exact
  sign / range checks; checks per dataset: contract, matrix entries (TOL_A), spectral radius (TOL_RHO), fractions
  (TOL_F), fast shares (TOL_S). `isolation_check.py` from #404488 (late_exit / late_disk paths) with this task's keys.
  Port script `dev/task-393445/port_verifier.py`. Tolerances are placeholders until calibration.
- `environment/Dockerfile` (as #404460), `solution/solve.sh`, `task.toml` (turing/hedge-burst-reflexivity, schema 1.4,
  verifier caps = agent caps, timeout 5400 above the 4800-s session bound).
- Correct alternatives (`dev/task-393445/alt/`): `comparator.py` (self-contained: 12-state MMPP level by Baum-Welch,
  log-spaced histograms, leg cap 25, 600 sweeps, seed 1) and `exact_variant.py` (reference constants only: leg cap 30,
  30-s 61-point level grid, 80 / 24 histogram bins, seed 2).
- Negative science controls: `evidence/control_sem.py` (generated by `make_control_sem.py` from the reference; modes
  nolegs, noasym, legnofast, nofast, noinherit, nolevel, hourblocks, aggregate2), #393492's estimate.py unchanged
  (`v393492`), GPT smoother at widths 3 and 15 (`smoother_gpt.py`, #393492's port + fast_share = 0; NOT shipped, near
  copy). Exploit / contract / isolation controls `evidence/controls.py`, Docker runner `run_controls.py` (docker
  create / cp / start, no bind mounts), `verifier_runs.py`, `offline_oracle.py`, `probes.py`, `compare_runs.py`,
  `collect_answers.py`, `synthetic_plots.py`.
- `dev/task-393445/invariant_ledger.txt` (R1-R22, ALL STATED).
- Docker: verifier image built (`hbr393445-verifier:local`, `docker build --load`: the default builder here is a
  docker-container driver). A control fit inside a container took 384 s against about 230 s on the host while other
  sessions saturate the CPU, so the science fits stay on the host.
- Reference on the shipped hidden files (`synthetic_plots.txt`): worst 0.028 (A) / 0.011 (rho) / 0.017 (f) / 0.022 (s).

## 7. instruction.md: drafted by Claude (author's request, 2026-11-11) — disclose every sentence

The author asked Claude to draft `tasks/task-393445/instruction.md` ("You will draft the instruction .md file. And
disclose it in the project logs."). Every sentence is Claude-written. Paragraphs 2-8 are new text written for
this task, not edited from #393492 or #404460 (whole-file difflib similarity 0.38 against each of them; the
paragraphs outside the mandated wording are at most 0.52 similar to any paragraph of either). Paragraphs 9-11 and the
closing line use the wording CLAUDE.md mandates. Numbers are the generator's facts (`tests/generate_data.py
--facts`) with margin, or the calibrated tolerances. Sentence by sentence:

1. Title: "Fast Hedges Inside Execution Bursts".
2. Development data (2 sentences): the three paths, no ground truth; three instruments 0, 1, 2 on one venue open
   around the clock, 28 consecutive days.
3. Files (4 sentences): `trades.csv` with an example absolute path, columns `time` (seconds, millisecond
   resolution) and `instrument`, sorted; `record.csv` columns `start` / `end` = 0 / 2419200; complete record;
   no earlier history.
4. Decisions and the exogenous level (9 sentences): one decision per trade, primary trade = earliest trade;
   exogenous or evoked by one earlier trade (the parent); exogenous intensity L_i(t) s_i(t); the daily profile
   repeats, may differ, max/min over any hour <= 1.3 (measured <= 1.19); L_i of form not given; exogenous
   ("no trade influences them", the directional wording CLAUDE.md requires); L_0, L_1, L_2 independent with one law;
   stationary, SD <= 0.9 x mean (measured CV <= 0.795); corr(L_i(t), L_i(t+u)) >= 1 - u/1200 for u >= 30 s
   (jump: e^(-u/tau) with tau >= 1500 s; semi-Markov: convex renewal correlation with slope -1/tau, tau >= 1600 s;
   log-OU on its 10-s grid, worst grid alignment: smallest margin 0.0023 at u = 31 s; ledger R7).
5. Bursts (9 sentences): single trade or burst; legs on any instrument 0.01-2 s after the primary trade (true clock);
   millisecond rounding can put a recorded delay up to 1 ms outside; legs have no legs; one leg-count law for the
   three primary instruments, variance <= 10 (measured <= 4.29); conditional independence of leg instruments
   (law may depend on the primary instrument) and delays (one law on the window); laws unknown, may differ between
   datasets; independent of time, level and how the decision was started, decisions executed independently; nothing
   in the record identifies decisions, primary trades, legs or parents.
6. Reactions (1 sentence + display + 6 sentences): every trade evokes in the same way whatever its role, two
   independent channels, a three-instrument linear Hawkes process on primary trades; the display
   `P[i][j] g_j(t - t_0) + F[i][j] \varphi(t - t_0)`; g_j shifted truncated Lomax on [0.02, 600] s with
   2 <= c_j <= 20 and 0.4 <= gamma_j <= 0.9; phi a density on [0.02, 0.5] s; one phi for every pair, form not given,
   may differ between datasets; P and F as expected numbers of decisions; cause inheritance (all trades of an evoked
   decision endogenous with the decision's parent, all trades of an exogenous decision exogenous).
7. Targets (5 sentences): "defined as follows"; A[i][j] counts every trade of every decision evoked through either
   channel; endogenous fraction = share of recorded trades; fast share formula and its meaning; rho(A) <= 0.75
   (measured 0.561-0.716 hidden).
8. Deliverable (5 sentences): program path and collected directory; command line, JSON with exactly three keys;
   `branching_matrix` ("entry $ j $ of inner list $ i $", no code span with brackets); `endogenous_fraction`;
   `fast_share`.
9. Additional datasets and execution (9 sentences, CLAUDE.md mandated wording with this task's numbers): same family
   and windows; "between 32,000 and 45,000 trades, at most 1.05 times as many as the largest development dataset"
   (hidden 32,360-44,009; development maximum 42,203, x 1.043); 600 s / 2 CPUs / 4096 MB / 10240 MB per run; runs
   sequential, no combined limit; no network, unprivileged, empty working directory and Numba cache; the `socket`
   / `io_uring_setup` / i386 sentence; reset sentence; exit status 0; read-only directories, writable working
   directory = the `HOME` environment variable, and `/tmp`.
10. Packages (2 sentences): Python 3.11 standard library and the four pins; development installs absent.
11. Accuracy (3 sentences): what each output is compared against; bounds 0.045 / 0.025 / 0.030 / 0.070 (filled
    2026-11-11 from the calibration, section 8; equal to TOL_A / TOL_RHO / TOL_F / TOL_S); variant-15 sentence.
12. Closing line (mandated).

Checked: no banned evaluation words (grep), no regex metacharacter inside a code span, every data file named with
one absolute example path, math as `$ ... $` with spaces and the display block surrounded by blank lines.

## 8. Calibration and negative controls (host fits, 2026-11-11)

Calibration (48 fits, rule of section 5; `dev/task-393445/evidence/calibration_table.txt`):

| check | worst error (fit) | x 1.25 | tolerance |
|---|---|---|---|
| matrix entry | 0.03398 (reference, hidden_4 k3) | 0.04248 | TOL_A = 0.045 |
| spectral radius | 0.01767 (comparator, hidden_2 k1) | 0.02209 | TOL_RHO = 0.025 |
| endogenous fraction | 0.02056 (reference, hidden_4 k3) | 0.02570 | TOL_F = 0.030 |
| fast share | 0.05575 (reference, hidden_5 k1) | 0.06968 | TOL_S = 0.070 |

Largest error-to-tolerance ratio of the 48 correct fits: 0.80.

Negative controls on the six shipped hidden files (largest / smallest per-file error-to-tolerance ratio, files
failed): v393492 10.39 / 4.33, 6/6; nolegs 8.08 / 3.84, 6/6; noasym 5.10 / 1.28, 6/6; legnofast 8.96 / 3.71, 6/6;
nofast 10.39 / 4.33, 6/6; noinherit 13.18 / 9.62, 6/6; aggregate2 10.39 / 4.33, 6/6; nolevel 1.82 / 0.83, 4/6;
GPT smoother widths 3 and 15: 10.39 / 6.03, 6/6.

`hourblocks` (free hourly levels instead of the Markov level) passes all six files (largest ratio 0.77). It is not a
crux-free control: it models a time-varying level, only in another form, and hourly blocks follow a level whose
correlation time is 25-60 min. Consequence: the level crux is "model a time-varying level at all" (nolevel fails
4/6, by up to 1.82 x); the form of the level model is not a crux. Not shipped as a negative control, not replayed;
stated in the README. No specification or file was changed after these results.

## 9. Class-edge attack (2026-11-11)

`dev/task-393445/evidence/edge_specs.py`, two specifications at the edges of the stated class, two realisations each
(seeds 9101 / 9102 + 1000 r; every stated bound and the 32,000-45,000 size range asserted; Bs and Bf scaled by one
factor to rho(A) = 0.74). First drafts violated the class and were corrected before any fit: rho 0.93 (legs
multiply B by I + M; fixed by scaling), log-OU tau 1800 s at log-SD 0.76 broke the correlation bound (tau 2200 s),
71k / 47k trades (exogenous rates lowered). Reference (host): worst 0.023 / 0.017 / 0.008 / 0.064, largest ratio
0.91 (fast share, edge_burst k1: leg-count variance 9.69 with 3.5 % of bursts above the 15-leg cap). Passes; the
variance edge is the tightest place of the class. `evidence/edge_stress.txt`; README Identifiability paragraph.

## 10. Final validation in Docker (2026-11-11, final version)

The author removed the container-count rule from CLAUDE.md (and the memory) this evening; the runs then went in
three parallel streams beside another session's containers (`dev/task-393445/evidence/stream{A,B,C}.ps1`).
- Offline oracle run (agent image, `--network none`, 2 CPUs, 4096 MB): exit 0, 406 s, installed estimate.py
  sha256-identical to `solution/estimate.py`.
- Five verifier runs on that artifact: reward 1 each, 34/34 checks, 34 distinct CTRF records, 600-849 s, one
  diagnostics.json SHA-256 across the five. Errors in the verifier image: 0.032 / 0.012 / 0.020 / 0.024 (host fits of
  the same files differ by at most 0.006: Linux vs Windows floating point in a stochastic EM; all below the worst
  calibration errors, so the tolerance rule is unchanged).
- Correct alternatives run live: comparator reward 1 (1693 s for six files), exact_variant reward 1 (1572 s).
- All 30 controls as expected (`control_results.json`): oracle and three isolation probes 1; every negative science
  control, baseline, exploit and contract control 0.
- Isolation check: all 13 exit paths and the limits probe PASS. Fault probes (collect error, session bound,
  SIGTERM, SIGKILL): reward 0, no reward.json. Read-only probe PASS. Regeneration in the image byte-identical.
- `synthetic_plots.txt` regenerated from verifier run 1's outputs; README filled (Verification, Identifiability,
  Validation runs, Controls); evidence shipped by `dev/task-393445/ship_evidence.sh` (32 files).
- `python tools/make_upload.py --check 393445`: OK. `invariant_audit.py`: no unstated relation (ledger ALL STATED).

## 11. Checklist review (read-only subagent, docs/REVIEW_CHECKS.md item by item, 2026-11-11) and fixes

FAIL (A3.2 / C2.0): every level form has a log-normal marginal and the reference's level prior is log-normal, but the
instruction did not state it. Fixed in the instruction and ledger R7b; README Identifiability updated. Doubtful items
fixed in the instruction. Instruction changes (Claude-drafted, for disclosure):
1. Paragraph 4: "has the same distribution at every time" -> "has the same log-normal distribution at every time".
2. Paragraph 6: "through two independent channels; together they form a three-instrument linear Hawkes process on
   primary trades." -> "through two independent channels, and the contributions of all earlier trades add up." (legs
   excite too; the old clause could be read as primary trades only).
3. Paragraph 7, fast-share gloss: "the fraction of the decisions evoked by one instrument-$ j $ trade that come from
   the fast channel" -> "the share of fast-channel decisions among all decisions evoked by instrument-$ j $ trades"
   (ratio of expectations, as the formula defines).
4. Paragraph 11, first sentence: "Accuracy is measured by absolute error against the true values ..." -> "On each
   additional dataset, each entry of `branching_matrix` estimates the corresponding entry of $ A $, ..." (requirement
   form, A0).
B1.7: control `noasym_legnofast` (two mistakes with opposite spectral-radius biases) added to control_sem.py (only the
MODES table changed: the other modes' outputs stay valid). Template-wide notes (x32 system calls refused but not
stated; the 4800-s session bound vs "no limit on their combined time") reported to the author, not patched here.
No data, tests or tolerances changed.
Result of `noasym_legnofast` (host fits, graded in the verifier image by replay): reward 0, 18 of 34 checks failed;
per-file worst ratio 2.49-7.95; the radius biases partly cancel (|drho| 0.006-0.020 on four files) but the matrix
entries (0.11-0.17) and fast shares fail on every file. README controls table and Difficulty updated.

## 12. Upload build (2026-11-11)

`python tools/make_upload.py --check 393445`: OK. Zip `uploads/task-393445.zip` built (v1.0.0, 63 files, 1.62 MB,
sha256 3369a1e94d56...). No earlier platform copy of this id existed (the old task's register entries were removed
with it), so nothing was moved to superseded/. Recorded with `--mark-uploaded 393445 --on 2026-11-11` (memory:
the author uploads every built zip); `--check 393445` afterwards: OK. Nothing committed.
