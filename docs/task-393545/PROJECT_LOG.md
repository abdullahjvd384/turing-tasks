# Task #393545 — PROJECT_LOG

The platform id #393545 held earlier tasks (most recently fleet-tyre-replacement-counterfactual-schemes, removed as
done in commit d06893f on 2026-11-01; before that employment-state-dependence, amr-composite-effective-conductivity,
collar-records bout lengths). Nothing of the earlier designs (design, generator, estimator, instruction) is reused;
the id is reused for a new task as the author's brief names it.

## 1. Brief (2026-11-01)

Author's brief: study #381730 (hawkes-branching-inference) and build a new task that is strongly similar in
mathematical structure and reasoning, by **cross-domain adaptation** (as #393534 did), with a meaningful new
mathematical challenge; adversarial difficulty is the top priority. No model trials, no benchmark credits.
instruction.md: Claude drafts it and lists every sentence for disclosure (author's standing choice, memory
`claude-drafts-instructions`). Maximum parallelism allowed (no stale jobs were found on the machine at start).

## 2. Idea (Phase 1)

#381730: three-type linear Hawkes order flow, truncated power-law kernels per triggering type
($ 1 \le c_j \le 10 $ s, $ 0.4 \le \gamma_j \le 0.9 $, support 600 s), background = time-of-day shape x hidden
activity level of unstated form (correlation bound $ 1 - u/420 $), sessions, recording outages in which events
continue and trigger. Scored: branching matrix entries, spectral radius, endogenous fractions.

Cruxes already used by sibling tasks (not reused): co-evoked common-mode clusters (#393534), level scaling responses
(#404444), unrecorded caller species (#381774), storage selection (#392708), post-alarm silence (#392739), salience
dispersion (#393474), burst cause inheritance / propensity (#393492, #404460), split orders (#394683), per-type
lockout (#393448), poll censoring (#393406, #393413), sampled logging (#393540), clock offsets (#393445),
sub-threshold ETAS triggering (old #393492). Solved families (memory `solved-crux-families`) excluded.

Candidates considered and rejected without a build (reasons): rate-dependent catalogue incompleteness (ETAS
domain already used by the old #393492; masking by recorded events reduces to a predictable outage); per-window
API quotas / token-bucket throttling / non-paralysable dead time (the blocked periods are stopping times of the
recorded record, so the outage likelihood is exact: an agent who knows #381730 solves it); syslog run-length
aggregation (uniform imputation of interior times likely within tolerance); label confusion with a known matrix
(Whittle with the known mixing is exact: solved-family 3 pattern); binned counts (Whittle on aggregated counts is
published, Cheysson & Lang 2022).

**Chosen: cross-domain to neuroscience — spike trains of three coupled neurons with short-term synaptic
depression.** #381730's structure transfers exactly (three neurons, truncated power-law response kernels on
[0, 600] ms with the same ranges, a hidden network-state level of unstated form with the same correlation bound in
ms, recording blocks, artifact-rejected gaps in which spikes continue). New crux: every spike's evoked output is
scaled by the presynaptic neuron's synaptic efficacy $ e_j \in (0, 1] $, depleted by that neuron's own recent spikes
(recorded or not) and recovering within 500 ms (Tsodyks & Markram 1997; Abbott et al. 1997). Scored: the resting
coupling matrix $ A $ (efficacy 1), its spectral radius, the evoked fractions.

Why it is a genuine bottleneck:
- A linear Hawkes fit (the #381730 reference itself) returns the activity-weighted *effective* coupling
  $ A \bar e $, biased low by 25-50 % (mean efficacy at spikes 0.5-0.75), and its simulations reproduce the data's
  first-order structure; nothing in the counts flags it.
- With depression the resting network may be **supercritical** ($ \rho(A) $ up to about 1.2-1.3) yet stable
  (depressing synapses self-organise near criticality; Levina, Herrmann & Geisel 2007): the habitual
  stationarity constraint $ \rho(A) < 1 $ of Hawkes fitting is wrong here.
- The efficacy form is not given (forms vary by dataset: multiplicative resource with linear recovery, per-spike
  age factors, spike-count divisive), so it has to be modelled flexibly and $ A $ pinned by spikes at full
  efficacy; spikes inside artifact gaps deplete the efficacy unseen.
- #381730's hidden-level crux stays (block models read regime persistence as excitation).

## 3. Kill-fast bench (`dev/task-393545/proto/`, 2026-11-01)

Generator `proto/gen.py` (heap simulation in time order; each spike's efficacy known when processed; parent labels
exact). Prototype reference `proto/est.py` = #381730 EM + presynaptic efficacy table (class "no own recorded spike
in the preceding 500 ms" fixed at 1; artifact-overlap class free; otherwise (spike count 1-4+, age of the latest
spike in 5 bins) free; closed-form coordinate ascent on (A, efficacies)).

| file | form | rho(A) | rho_eff | ref max dA / drho / max df | no-efficacy (linear #381730) |
|---|---|---|---|---|---|
| p1 | resource | 0.778 | 0.530 | 0.031 / -0.036 / 0.007 | 0.225 / -0.269 / 0.028 |

Full bench (`proto/out/`, `proto/cmp.py`; p1, p4 resource; p2 age-factor; p3, p5 count; p4, p5 supercritical
rho(A) 1.20 / 1.14):

| method | p1 | p2 | p3 | p4 | p5 |
|---|---|---|---|---|---|
| reference (efficacy table, jump level) | 0.031 / -0.036 | 0.055 / +0.005 | 0.020 / +0.001 | 0.049 / -0.030 | 0.040 / -0.019 |
| comparator (product-form efficacy, log-AR(1) level) | 0.029 / +0.002 | 0.064 / +0.014 | | | |
| linear Hawkes + level (#381730 reference) | 0.225 / -0.269 | | | 0.454 / -0.552 | |
| Tsodyks-Markram exponential recovery (robust profile M-step) | 0.049 / +0.025 | 0.113 / +0.065 | | | |
| efficacy by time since the latest spike only | 0.037 / +0.005 | 0.114 / +0.071 | 0.026 / +0.019 | 0.067 / +0.053 | |

(max |dA| / d rho.) The evoked fraction is robust for every method (max |df| <= 0.032): it is scored for
completeness, the crux sits on A and rho. A first TM implementation (Nelder-Mead in logit space, A fixed)
collapsed to U = 0 on p2 / p4 (optimiser artefact, not a fair control); the profile M-step with a grid start
fixed it. A patch script once matched the wrong anchor and blanked est.py; restored from est_backup.py, re-patched.

## 4. Go/no-go (2026-11-01): GO

- Information wall: the reference meets A within 0.02-0.055 and rho within 0.036 on every bench file; the
  comparator agrees (two structurally different nuisance models).
- Crux margins: the linear fit misses rho by 0.27-0.55 (7-14 x a 0.04 tolerance); the TM default and the
  last-spike-only efficacy each miss on at least one form by about 1.6-1.8 x on rho; capping rho(A) at 0.99 fails
  every supercritical file by construction.
- Shortcut: the GPT pooled smoother is a linear fit, so it inherits the 0.2-0.5 bias.
Open risk (stated in README): a careful agent that models depression flexibly AND the level correctly can pass;
difficulty against the roster models is unproven (no trials).

## 5. Build (2026-11-01)

- `tests/generate_data.py`: final generator (specs: dev seeds 11-13, hidden 101-106; forms resource / age-factor /
  count rotate; hidden rho(A) 0.62-1.25, three supercritical; rho_eff 0.44-0.68; 17,442-26,604 recorded spikes).
  Shipped files generated once from these pre-registered seeds; regeneration byte-identical on Windows.
- `solution/estimate.py`: clean reference (the prototype's `classes` mode; block-aware history), 80-101 s per
  hidden file on the loaded laptop.
- Verifier: `dev/shared/verifier_template/` copied, names/keys adapted (`dev/task-393545/adapt_verifier.py`).
- Evidence scripts (`dev/task-393545/evidence/`): `variants.py` (prototype with modes: comparator, AR-level variant,
  noeff, nolevel, tm, renewal), `smoother_gpt.py` (generated by `make_smoother.py` from the shared core),
  `run_queue.sh`, `calibrate_table.py`, `facts.py`, `collect_answers.py`, and from #404444 `controls.py`,
  `run_controls.py`, `isolation_check.py`, `final_validation.sh` (names adapted).
- Calibration fits: reference and comparator on the six shipped hidden files (k = 0) and one fresh realisation
  of each hidden spec (k = 1, seed + 1000); AR-level variant on k = 0.

## 6. instruction.md: drafted by Claude (author's standing choice) — disclose every sentence

Every sentence of `tasks/task-393545/instruction.md` was drafted by Claude (Opus 5.5) on 2026-11-01, following the
CLAUDE.md instruction rules (variant-13 result sentence, limits sentence with every cap, sandbox sentence, reset
sentence, exit-status sentence, required last line) and the sibling instructions' sentence forms (#404444,
#404460). For disclosure, the drafted content, paragraph by paragraph:
1. Title "Coupling of Three Neurons with Depressing Synapses".
2. Development data location; three neurons, 24 blocks of 120 s; no ground truth.
3. File formats: `spikes.csv` (ms clock, sorted, 0.001 ms resolution, labels 0-2), `blocks.csv` (block b runs
   from 150000 b to 150000 b + 120000), `artifacts.csv` (inside blocks, 0.5-3 s each); recording rule.
4. The intensity formula (display math) with the sum over earlier spikes of the same block recorded or not; the
   delay density (truncated power law, $ 1 \le c_j \le 10 $ ms, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond
   600 ms); meaning of $ A[i][j] $ (efficacy 1; rows evoked, columns firing); definition of an evoked spike.
5. Efficacy (short-term depression): $ e_j(t) $ in (0, 1], independent of the evoked neuron, a deterministic
   function of neuron j's earlier spike times in the same block (recorded or not), form unspecified and may differ
   between datasets and between neurons; equals 1 after 500 ms without a spike; adding a spike
   never increases it; non-decreasing between consecutive spikes.
6. Background: shape identical in every block, may differ by neuron and dataset, max/min within any 10 s at most
   1.5 (generated at most 1.397); level random within blocks, form unspecified and may differ between datasets,
   exogenous, independent between neurons and blocks, one law per dataset that does not change over a block,
   $ \operatorname{corr}(L_i(t), L_i(t+u)) \ge 1 - u/420 $.
7. Artifact spikes deplete and evoke like every other spike; artifact segments independent of spikes and levels.
8. Deliverable path, run command, output keys `coupling_matrix` / `evoked_fraction` and their meaning.
9. Additional datasets (same family, format, three neurons, block layout, 500-ms efficacy rule; 17,000-27,000
   recorded spikes, at most as many as the largest development dataset); the limits sentence; sequential runs;
   sandbox sentence; reset sentence; exit status; read-only paths and writable locations.
10. Allowed packages.
11. Accuracy requirements with the tolerances; variant-13 sentence.
12. Required last line.
Facts behind every number: `dev/task-393545/evidence/facts.py` (output in `solution/evidence/facts.txt`).

## 7. Calibration and controls (2026-11-01, laptop fits, `dev/task-393545/cal/`)

- Comparator v1 (pure product form, log e additive over the earlier spikes' age bins) missed hidden_6 (count
  form, 1/(1 + kappa n) is hyperbolic in n, the product form geometric): 0.076 / -0.074. Its own
  misspecification, not a data issue; the first six comparator outputs moved to `cal/old_comp/` and not used.
  Comparator v2 adds count terms 1[n >= m], m = 2..5 to log e (still structurally different from the reference's
  table): hidden_6 0.056 / -0.024.
- Class-edge set edge_1 (U up to 0.9, T up to 499 ms, c and gamma at both bounds, dwell 420 ms, rho 1.29):
  reference 0.023 / +0.012 / 0.010.
- Class-edge set edge_2 (latest-spike-only efficacy, feed-forward A with zeros, c = 10 / 1 / 5, dwell 420 ms):
  entries within 0.039, but rho +0.056: EM keeps every entry positive, and in a non-normal (feed-forward) matrix
  spurious reverse entries of 0.003 raise rho by about 0.03 (eigenvalues move like the square root of such
  perturbations). Fix (before the tolerances were set, applied to every estimator except GPT-6's smoother):
  entries below 0.01 are reported as 0. edge_2 rho +0.023; every other fit changed by at most 0.0013 in rho.
  Stored outputs re-thresholded by `evidence/normalize_outputs.py` (post-fit rule, identical to a re-run).
- Input-domain audit (REVIEW_CHECKS C2.0, the #404444 AR FAIL): the instruction says the level form "may differ
  between datasets", but every spec used the Markov jump form, so a solver hard-coding it could pass. Before
  the tolerances were set, hidden_3 and hidden_5 were switched to a log-Ornstein-Uhlenbeck level (Gaussian AR(1) of
  log L on a 10-ms grid, correlation time 1200 / 1500 ms, corr bound checked for every u in `facts.txt`). Only
  those two files changed (per-spec seeds); their k = 0 and k = 1 files were regenerated and restaged, every fit on
  them moved to `cal/old_level35/` and re-run (`evidence/stale_check.py` catches fits started before the
  restage). The efficacy form already varies (three forms) and the efficacy table is per neuron, so "may differ
  between neurons" is covered by the oracle.
- Final calibration (30 fits of ref / comp / arlevel): worst 0.0557 / 0.0362 / 0.0371 -> TOL_A 0.070, TOL_RHO 0.050,
  TOL_F 0.050 (1.25 x rule, 0.005 grid). Control margins per hidden file (`control_margins.txt`): noeff 4.2-11.8 x,
  smoothers 3.2-11.9 x (all six files), nolevel fails 3/6 (worst 3.40), tm 2/6 (1.23), renewal 2/6 (1.89),
  rho_capped 2/6 (5.20 on hidden_4, 2.20 on hidden_6). tm and renewal: expected 0 (they scored 0; not informational).

## 8. Docker validation (2026-11-01, WSL, real images)

- Images built (`evidence/build_images.sh`); the agent image holds only /root/data and an empty /root/estimator.
- Stream A run 1: offline oracle run (agent image, --network none, solve.sh): exit 0, 534 s for the three dev
  datasets (both streams sharing the laptop); artifact sha256 identical to solution/estimate.py.
- Stream B run 1: every control as expected (29 graded; correct alternatives and isolation probes 1, all others
  0); reward fault probes (collection error, 20-s session limit, SIGTERM, SIGKILL) all leave reward.txt = 0;
  exit-path isolation check ALL PASS. Regeneration: every data file identical, but ground_truth.json differed in
  two spectral radii at the 15th digit (Windows vs Linux LAPACK). Fix: spectral radii rounded to 12 digits in
  the generator (`tests/generate_data.py`), ground_truth.json regenerated; in the rebuilt verifier image every
  hidden and development file and ground_truth.json now regenerate byte for byte (sha256 99775a33...).
  Because tests/ changed, the five verifier runs of stream A (in progress on the old image) were stopped and both
  streams re-run on the final version (A2: five sequential verifier runs on the same oracle artifact; B: controls,
  probes, isolation). Run-1 logs kept in `dev/task-393545/evidence/logs/stale_run1/`.

## 9. Pre-upload review (read-only subagent, 2026-11-01) and fixes

Findings acted on: README sentence "(iii) Outside 600 ms only the level correlates spikes" was false (multi-generation
cascades also reach there) -> rewritten; a literal backspace byte in README `$ A \bar e $` fixed; `rho_capped`
wording corrected (passes hidden_2 at 0.98); level description (jump regimes 450-1100 ms, log-OU on hidden_3/5),
rates (2.0-3.7 Hz) and artifact share (of the recording time) corrected; the silent-spike share and counts, level
sd/mean, recorded rates and artifact edge gaps added to `facts.py` / `facts.txt`; sibling task ids removed from the
README; the comparator's structural differences stated; edge_2 narration restated as an approximation with its size.
Finding 1 (the depression-FORM shortcuts `tm` / `renewal` fail only narrowly, 1.01-1.89 x on 2 of 6 files): not
fixed by regeneration (a full recalibration and Docker cycle, about 3 h); instead the README no longer counts the
form as a crux: the barrier claimed is the linear-fit trap, the supercritical trap and the hidden level. Open
decision for the author: strengthen by forms further from exponential-recovery TM.
Finding on comparator independence: it shares the EM skeleton with the reference (stated in the README).

Instruction edits after the review (Claude, for disclosure; tests unchanged):
13. Artifact sentence: added "at least 1 second from the block start and end" (generator: start uniform in
    [1000, BLOCK - length - 1000] ms; measured minimum gap 1065 ms).
14. "So $ A[i][j] $ is ..." -> "Here $ A[i][j] $ is ..." (no consequence-sentence form).
15. Shape: "is the same function of the time since the block start in every block" -> "is a quadratic function of the
    time since the block start, the same in every block" (input-domain: every generated shape is quadratic).
16. Level: added "The standard deviation of $ L_i(t) $ is at most 0.9 times its mean" (generated at most 0.795).
17. Deleted the padding sentence "Spikes inside artifact segments change the efficacy of their neuron and evoke
    spikes like every other spike." (the intensity and efficacy sentences already say "recorded or not").

## 10. Final validation and delivery (2026-11-01)

Final version (tests/ after the ground-truth rounding; instruction and README after the review fixes; tests and
solution unchanged by those fixes): stream A2 five verifier runs on the offline oracle artifact (sha256 0763a24d...)
reward 1 each, 28/28 checks, byte-identical diagnostics.json (8ce599c0...), 345 s for six datasets when alone;
stream B 29 controls as expected, fault probes reward 0, isolation ALL PASS, regeneration byte-identical.
Record: `solution/evidence/validation.txt`, `control_results.json`. `make_upload.py --check 393545` OK; zip
`uploads/task-393545.zip` (67 files, 1.15 MB) built and recorded as not uploaded; commit 1292c8d (task paths only;
the shared `uploads/submitted/register.txt` was left unstaged because it holds other sessions' changes).

## 11. Author actions

1. Review and disclose instruction.md (Claude drafted every sentence: sections 6 and 9).
2. Decide on the open weakness: the depression-FORM shortcuts (TM exponential recovery, last-spike-only) fail only
   narrowly; the README does not claim them as a crux. Strengthening = forms further from TM + full recalibration
   and Docker cycle (about 3 h).
3. Upload `uploads/task-393545.zip`, then run `python tools/make_upload.py --mark-uploaded 393545`.

## 12. Task Data Validation AR (2026-11-01, score 4.7): Scientific validity FAIL, check 10 physical premise

Every other dimension passed. The reviewer's table: coupling, depression, level, shape PASS; delay kernel FAIL —
"direct cortical evocation; fast monosynaptic effects span milliseconds to tens of milliseconds; at the long-tail edge
~24 % of kernel mass lies beyond 100 ms, materially changing A and fractions". Cause: #381730's order-flow kernel
(power law to 600, c 1-10, gamma 0.4-0.9) was carried across by changing seconds to milliseconds only.
Prevention (commit 527055a): CLAUDE.md Science design "Physical premise", REVIEW_CHECKS B1.9, TASK_DESIGN_PROMPT 1a,
LESSONS_LEARNED, memory `physical-premise-check`; audit of every task in docs/PHYSICAL_PREMISE_AUDIT.md (vocal family
flagged; other sessions' tasks not changed).

## 13. v1.1.0 (2026-11-01/02): physical monosynaptic kernel, full rebuild

- Kernel: truncated Lomax on [0, 100] ms, c in [1, 5] ms, gamma in [1, 2] (median delay 0.41-4.54 ms, at most 4.6 %
  of any response beyond 50 ms). Per-neuron values mapped from v1.0 by c' = min(5, 0.5 + c/2), gamma' = 1 + 2 (gamma -
  0.4) (`dev/task-393545/v11_kernel.py`); every other spec value and every seed unchanged. Applied to the generator,
  the reference (L_CUT 100), variants.py, the smoother builder and the edge specs. v1.0 outputs archived in
  `dev/task-393545/v1_archive/`.
- README: a Physical premise table (effect | generated | real-world range | source) for every generator effect, with
  the culture framing (Wagenaar et al. 2006; Eytan and Marom 2006), Fetz and Gustafsson 1983, Ostojic et al. 2009,
  Zucker and Regehr 2002, Sanchez-Vives and McCormick 2000; the missing synaptic delay stated as an idealisation.
- Calibration (30 fits): worst 0.0593 / 0.0559 / 0.0131 -> TOL_A 0.075, TOL_RHO 0.070, TOL_F 0.020.
- Controls (`control_margins.txt`): noeff 2.7-8.4 x and smoothers 2.6-8.4 x on all files; rho_capped 3/6 (3.7, 1.6,
  1.1); nolevel 2/6 (2.9, 1.5, both via fractions); renewal 2/6 (1.45); tm 1/6 (1.15). Every crux-omitting control 0.
- Edge sets: reference 0.041 / 0.010 / 0.004 and 0.022 / 0.015 / 0.006; comparator 0.033 / 0.014 / 0.006 and
  0.057 / 0.034 / 0.004.
- Docker (final version): offline oracle exit 0; five verifier runs reward 1, 28/28, identical diagnostics; 29
  controls as expected; fault probes reward 0; isolation ALL PASS; regeneration byte-identical; reference alone on the
  largest hidden files 214 / 222 s (limit 600 s; slower than v1.0's ~60 s per file).
- Note: the dev copy of final_validation.sh (from #404444) has no SEQ option: verifier runs went 2 + 2 + 1 in parallel.

Instruction edits in v1.1.0 (Claude, for disclosure):
18. Delay density: "for $ 0 \le s \le 600 $ and zero beyond 600 ms ... $ 1 \le c_j \le 10 $ and $ 0.4 \le \gamma_j \le
    0.9 $" -> "for $ 0 \le s \le 100 $ and zero beyond 100 ms ... $ 1 \le c_j \le 5 $ and $ 1 \le \gamma_j \le 2 $".
19. Recorded spikes per additional dataset: "between 17,000 and 27,000" -> "between 17,000 and 26,000" (generated
    17,132-25,859; largest development dataset 26,596).
20. Tolerances: 0.070 / 0.050 / 0.050 -> 0.075 / 0.070 / 0.020 (recalibrated).
task.toml version 1.1.0.

## 14. Second Task Data Validation AR (2026-11-02, score 4.7): Scientific validity FAIL, check 10 again -> v1.2.0

Reviewer: "the specified chemical-synaptic response begins at zero lag. For c = 1 ms, gamma = 2, about 75 % of its
mass falls within 1 ms, before ordinary chemical transmission and, for self-excitation, during neuronal
refractoriness. Calling the omitted delay an idealisation does not make that much immediate evoked activity
negligible." Everything else PASS (coupling, depression, rates, levels, shape, artifacts). One AR attempt left.

v1.2.0 (same seeds; data regenerated; full recalibration and Docker validation):
- Filter: alpha function after a latency, g_j(s) ∝ (s - d_j) exp(-(s - d_j)/tau_j), d_j in [2, 4] ms, tau_j in
  [1.5, 6] ms, support to 100 ms (peak 3.5-10 ms, half-width 3.7-14.7 ms, >= 99.6 % within 50 ms). Per-neuron values
  mapped from v1.1 (d = 2 + (c - 1)/2, tau = 1.5 + 4.5 (gamma - 1); `dev/task-393545/v12_physics.py`).
- Refractoriness (stated): excitability h = 0 for 2 ms after a neuron's own spike, linear to 1 at 5 ms (exact
  thinning in the generator; 5.5-11.4 % of candidate spikes removed; minimum recorded interval 2.0 ms).
- Self-coupling capped at 0.75 (0.80 on the class edge); the supercritical sets (dev_2, hidden_2, hidden_4) now reach
  rho > 1 through cross-coupling (new A for those three; radii kept: 1.10, 1.04, 1.25). Suggested by a read-only
  strict-premise subagent (risk: rho > 1 from the diagonal alone reads as independent self-exciting units).
- Times on a 20-kHz grid (multiples of 0.05 ms).
- Estimators (reference and variants): alpha filter; refractoriness enters the compensator exactly (per-neuron
  background exposure, evoked mass in recovery windows incl. the window owner's own self term, Simpson quadrature over
  the pair lists); filter parameters updated on the observed-data likelihood (the lag-histogram M-step could not move
  a latency below zero-weight lags: hidden_1 latency 2.63 vs 2.25 ms, diagonal -0.067), every iteration for 15, then
  every 5th; a first refr_loss missed the window owner itself (fixed). Reference alone 110 s on hidden_4.
- Smoother control: the stated filter family with analytic derivatives (checked against finite differences).
- Story / premise (after a second read-only strict review): three spike-sorted single neurons of a dissociated
  cortical culture, coupling absent to strong, short cascades outside network bursts (no network-wide bursts in the
  blocks); the level re-described as a per-neuron slowly varying excitability (Gal et al. 2010); depression recovery
  numbers and Varela et al. 1997; citations for cultures (Pasquale et al. 2008, Ito et al. 2014); facts.py rewritten.

Instruction edits in v1.2.0 (Claude, for disclosure):
21. Time stamps: "recorded to 0.001 ms resolution" -> "sampled at a 0.05 ms interval (every time is a multiple of 0.05 ms)".
22. Intensity: lambda_i(t) = h_i(t) ( L_i(t) s_i(t) + sum ... ) (excitability factor added).
23. Filter sentence: alpha function (s - d_j) e^{-(s - d_j)/tau_j} for d_j <= s <= 100, zero otherwise, latency d_j and
    time constant tau_j with 2 <= d_j <= 4 and 1.5 <= tau_j <= 6 (replaces the truncated power law).
24. New sentence: the excitability h_i(t) (0 below 2 ms since the neuron's own latest spike, recorded or not; (u - 2)/3
    between 2 and 5 ms; 1 afterwards or before its first spike in the block; acts on the true times before sampling).
25. A[i][j] defined "at full excitability (h_i = 1)".
26. Spike-count range: "between 16,000 and 24,000 recorded spikes" (generated 16,435-23,377; dev maximum 25,170).
27. "a network-state level" -> "a slowly varying excitability level".
28. Tolerances: set from the v1.2 calibration (section 15).
task.toml version 1.2.0.

## 15. v1.2.0 calibration, final reviews, re-validation and delivery (2026-11-02)

Calibration (30 fits, `solution/evidence/calibration_table.txt`): worst errors reference 0.0592 / 0.0491 / 0.0102,
comparator 0.0523 / 0.0388 / 0.0106, AR-level variant 0.0423 / 0.0170 / 0.0057 -> TOL_A 0.075, TOL_RHO 0.065,
TOL_F 0.015 (1.25 x worst, rounded up to 0.005). Control margins and edge sets: README Verification.

Final read-only consistency review (10 findings) and a third strict check-10 review (subagents), all text-only fixes
(no data change; `dev/task-393545/text_v12c.py`, `text_v12d.py`):
- Story: a VERY SPARSE dissociated culture (Wagenaar et al. 2006: "Except for the very sparsest cultures, all
  cultures exhibited globally synchronized bursts"), so the burst-free blocks agree with the cited source.
- A described as effective coupling (direct plus relayed through unrecorded neurons; Pernice et al. 2011), with the
  monosynaptic comparison (a few percent per spike in vivo), activity-weighted A e at most 0.48 (hidden_6), sparse
  cultures' stronger pair connections (Ivenshitz and Segal 2010; Biffi et al. 2013); units taken as excitatory,
  shared depression justified (Markram, Wang and Tsodyks 1998).
- Depression numbers corrected: the resource form refills a single spike's deficit U in U T = 77-288 ms (the README
  had T/2 for both gradual forms); age factors 250-480 ms; count form a step at W = 200-480 ms, disclosed with its
  integrated-deficit equivalent; faster than the cortical fits (half 38-240 ms vs about 260-550 ms), stated as the
  price of the 500-ms rule; slow components as a tonic factor. facts.py fixed (per-form single-spike recovery).
- The level is a background level (it scales the background only; Gal et al. 2010 cited for slow fluctuations only).
- Artifact gaps: amplifier saturation after noise or baseline excursions (no stimulation in the story).
- Citation scopes: Ito (organotypic), Berry and Meister (retina), Dittman/Regehr and Wang/Kaczmarek (non-cortical),
  Rall cited for the alpha function; Gray and McCormick and Eytan and Marom dropped.
- Stale words removed: task.toml "heavy-tailed", "network-state"; estimate.py docstring (lag histogram, refractory
  loss, 19-50 %), unused kernel_obj deleted; generate_data.py "Lomax" comment; make_smoother.py version comment.
- README numbers matched to facts.txt (jump regimes 0.45-0.9 s on hidden files, 21-32 % on the hidden files,
  0.26-0.78, artifacts 5.0-10.1 %, edge self-coupling 0.8 "above every graded set", v1.0 edge numbers dropped).

Instruction edit (Claude, for disclosure):
29. "a slowly varying excitability level" -> "a slowly varying background level" (the level scales the background
    only; "excitability" is the refractoriness factor h_i).

Because estimate.py and generate_data.py changed (comments / unused function only), the Docker validation was re-run
on the final files (`dev/task-393545/evidence/logs/final/`, previous run in `logs/v12a_final/`).
Re-validation results (final files): offline oracle exit 0 (363 s, sha256 identical); five verifier runs reward 1,
28/28 checks, byte-identical diagnostics.json (862-1106 s per session, two at once); 29 controls exactly as before
(same rewards and failed-check counts); fault probes leave reward.txt = 0; regeneration identical. The isolation
check run in parallel with two verifier sessions reported cpu_widen FAIL (CPU-time watchdog: under contention the
widened probe could not get more than 2 CPUs of time; `logs/final/isolation_check_under_load.log`); re-run alone:
ALL PASS (cpu_widen stopped at 20.4 s CPU in 5.4 s). determinism.log lost the run-3 line to a concurrent append; it was
restored from the stream log (`logs_v12c_A.txt`).

## 16. Similarity gate waived by the author (2026-11-02)

The new re-skin gate (commit 6f35efc, after the #392708 Run Checks refusal) refuses v1.2.0: solution code 72 % to
#393534 (all code under solution/, evidence scripts from the shared templates included), estimate.py 84 % to
#381730's (this task is the brief's cross-domain adaptation of #381730), instruction 53 % to #393534. Options put to
the author: rewrite estimator / evidence / instruction text (5-7 h), retire the task, or upload as is. Author's
decision: upload as is. Zip built with only `similarity.violations` waived (scratchpad wrapper around
make_upload.py; every other check passes): uploads/task-393545.zip, 68 files, sha256 cf086188...c1cfd. Risk stated
to the author: a Run Checks refusal as a re-skin, with a penalty like #392708's.
Disclose on upload: instruction items 1-29 (sections 6, 9, 13, 14, 15), all drafted by Claude.
