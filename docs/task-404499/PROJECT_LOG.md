# Task #404499 — PROJECT_LOG

## 1. Brief (2026-11-08)

Author's brief: study #381730 (hawkes-branching-inference) in depth and build a new, complete, highly challenging task
that is strongly similar in mathematical structure, reasoning and complexity, with a meaningful new mathematical
challenge (closely related variant or cross-domain adaptation). Adversarial difficulty first; reference solution,
independent verifier, tests; no model evaluations, no benchmark credits; latest project instructions. All four cores
are used by another session: before any heavy job (probes, calibration, Docker) stop and ask the author, who frees the
CPU by hand (memory `heavy-cpu-ask-author`). instruction.md: drafted by Claude, every sentence listed for disclosure
(memory `claude-drafts-instructions`).

Session start: `python tools/make_upload.py --check all` run (light). Open refusals of other tasks (381730 REFUSED with
23 problems and ZIP STALE; PLATFORM COPY AT RISK on 381774/381775/392739/392762/393474/393492/393534/393540/394683/
404444 for the CTRF / README-plot / live-alternatives rules, etc.) reported to the author, not touched (not this task).
No earlier content under #404499 in the tree or in git history (checked `git log --all -- '*404499*'`).

## 2. What #381730 is (studied: instruction, README, generator, reference header, calibration and control tables)

Three-instrument linear Hawkes process of order-flow event times, 20 sessions of 6.5 h, kernel `A[i][j] g_j(s)` with
`g_j` a truncated Lomax on [0, 600] s (c in [1, 10] s, gamma in [0.4, 0.9], stated), background = smooth time-of-day
shape x hidden activity level (Markov jump, lognormal regimes, mean dwell 7-20 min; form hidden, stated bound
corr >= 1 - u/420), recording outages (events continue, unrecorded). Scored: 9 entries of A (tol 0.10), spectral radius
(0.07), realised endogenous fractions (0.10). Reference: EM over parents with the level path integrated out by
forward-backward (30-s grid, 61 log levels). Crux: block / random-effect levels read regime persistence as
excitation. Known weakness: the careful Opus blind trial passed v5 with a latent AR(1) level and MCMC (README).

## 3. Idea (Phase 1)

### 3a. What the repo already uses (do not rebuild)

Fifteen sibling tasks reuse the #381730 skeleton: per-instrument and shared levels (381730, 390027, 393413),
venue / poll-censored / interval-rounded times with the "jitter" control (392869, 393406, 393413), unrecorded
callers (381774), salience dispersion (393474), level-dependent excitation (404444), bursts / inherited propensity
(393492, 394683, 404460), sampled logging (393540), counterfactual load (392762); ETAS with short-term aftershock
incompleteness is being built now by another session under #404510 (untracked folders, not touched). Solved families
(memory `solved-crux-families`): NPMLE frailty, homogenisation, linear branching with known detection (first-moment
transfer function), queue-observed Hawkes, Gibbs inhibition with a smoothing crux.

### 3b. Candidates considered (one paragraph each, kill reason where killed)

1. **Complete temporal aggregation (chosen).** Same process as #381730, but only per-minute trade counts of the three
   instruments are available (1-minute bars, the standard vendor product), with missing bars during feed outages.
   The kernel acts on seconds (c in [1, 10] s), so most triggering happens inside one minute and is invisible in time:
   it shows only as extra within-minute variance, exactly where the hidden activity level also puts its variance.
   Identification is second-order: cascade (cluster) variance is linear in the local mean rate, level (Cox) variance
   is quadratic in it, and the stated smooth intraday shape moves the mean rate by a factor of several within each
   session; the direction of cross-excitation comes only from the asymmetric cross-covariance at lags of one or more
   minutes (the heavy kernel tail). Defaults that fail by construction:
   - bin-level autoregressions (INAR(p), Kirchner 2017; Poisson autoregression with lagged bars) cannot use lag 0:
     within-minute triggering is lost and rho is biased LOW;
   - spreading each bar's events uniformly over its minute and running a continuous-time Hawkes estimator (the
     #381730 reference itself: the previous winner's method) loses the within-minute order, so same-minute
     cross pairs are split between both directions; for a nonnegative matrix rho(A) <= lambda_max((A + A^T)/2), so
     symmetrisation biases rho HIGH (and the off-diagonal entries towards each other);
   - a stationary binned-Hawkes spectral fit (Cheysson & Lang 2022) without the level reads level variance as
     excitation: rho HIGH.
   Correct methods: (a) exact first and second moments of the binned non-stationary Cox-Hawkes process
   (dN = Psi * (mu dt + dM), Cov = Psi * [Cov(mu) + diag(E lambda)] * Psi^T, binned exactly) inside a Gaussian
   composite likelihood; (b) data augmentation of the latent within-minute event times and parents (stochastic EM),
   structurally independent. Outages are handled exactly by (a): the process is unchanged, the bars are just missing.
   Risk: information wall (bars carry less information than event times; #381730's reference already used most of
   its tolerances with event times) -> go/no-go check 1; overlap with the poll-censored siblings is structural only
   (no exact-time anchor here, a different identification argument, different reference).
2. **Random reporting latency per feed** (recorded time = true time + latency): children recorded before parents,
   spurious lead-lag. Premise weak outside logging pipelines (consolidated-feed latencies are far below c); overlaps
   392869's off-exchange reporting story; rho nearly invariant (pairs stay close). Not pursued.
3. **Slow endogenous channel vs exogenous level** (two-time-scale excitation, so the #381730 diagnostic "correlation
   beyond the kernel support is exogenous" is false): the slow self-channel and a persistent level have the same
   second-order structure; identification only through linear-vs-quadratic scaling or higher order. Identifiability
   too weak to defend. Not pursued.
4. **Proxy covariate contaminated by the events** (bad-control trap: an activity proxy that responds to trades
   absorbs excitation): the joint law of the proxy must be stated (CLAUDE.md), which defuses the trap; the story is
   artificial. Not pursued.
5. **Refractoriness / dead time** (SPAD afterpulsing and crosstalk): the conditional intensity stays a function of
   the observed history, so the exact likelihood is written in one step (HARDENING rule from #393490); the
   physical time-scale separation kills the level crux. Killed on paper.

### 3c. Go/no-go plan for candidate 1 (needs CPU: ask the author first)

Prototype in `dev/task-404499/proto/` (gen.py, moments.py, attacks.py, probe.py). Bench of 6-8 parameter sets
(different from #381730's), 20 and 40 sessions:
1. Information wall: the moment reference on bars against #381730's reference on the exact event times.
2. Shortcut margins: INAR(10) Poisson autoregression; reference without the level; #381730's reference on jittered
   times; GPT-style smoother level + autoregression at two widths; Fano-factor rho. Each must miss by >= 2x the
   intended tolerance on at least one file, and no pair of mistakes may cancel into a pass.
3. Two starts of the reference (level variance high / low) must agree.

### 3d. Prototype status (2026-11-08, light work only)

- `proto/gen.py`: vectorised cluster simulation (immigrants by thinning under the regime level, offspring generation
  by generation, children after the close never born), minute-aligned outages, bar counts; writers for the #381730
  input format (exact times, or each bar's events spread uniformly over its minute = jitter control). Bench `p1`-`p6`
  (new parameter sets, several with strongly directional cross-excitation).
- `proto/moments.py`: the moment reference. Checked against 1000 simulated sessions without outages (spec p1): bar
  means and the 3x3 lag-0/1/2/5/15 covariances agree within sampling noise (e.g. lag 0 diagonal model
  1.067/0.836/0.893 vs empirical 1.045/0.843/0.888; lag 1 model 0.157/0.100/0.107 vs 0.154/0.102/0.099). With 60
  sessions the same comparison was off by up to 0.11 on one entry: pure sampling noise, but a warning for the
  information wall. One composite-likelihood evaluation: 0.32 s (20 sessions, outages), after replacing the per-source
  einsum (73 s) by pre-computed offset outer products. A full fit (L-BFGS-B, numerical gradient, 17 parameters):
  several minutes per dataset; analytic gradients are needed later for the 600-s limit.
- `proto/attacks.py`: INAR(10) linear Poisson autoregression with half-hour time-of-day effects; the same with a
  smoothed per-session level (w = 5, 15 bars). `proto/probe.py` driver; `proto/run_probe1.sh` launcher (two streams).
- Waiting for the author to free the CPU for probe 1 (about 1 h on two cores).

### 3e. Go/no-go probe 1 (2026-11-09, CPU freed by the author at 02:27; 4 streams)

Speed-ups first (all checked against the old code): martingale part of the block covariances as one banded
convolution per session (`FastCov`, equal to 1e-15, 7x faster), FFT design matrix in the shape fit, exact gradient
(`proto/grad.py`: reverse mode through blocks / band / level part, forward mode for the 15 kernel parameters; equal to
central differences to 4e-8). A is now optimised directly with box bounds (log-A could not reach exact zeros).
One fit at 20 sessions: about 1.5 min on one loaded core (was 10 min).

Results (20 sessions; dA = max entry error, drho, df = max fraction error):
- Rate as in the first bench (about 1 recorded trade per bar and instrument): reference p1 dA 0.088 / drho +0.088 /
  df 0.095, i.e. as poor as the shortcuts: information wall. nll at the truth 287 above the optimum.
- #381730's reference on the exact times (the information ceiling, x1): dA 0.034 / 0.057 / 0.037 / 0.011 / 0.076 /
  0.013 on p1-p6.
- Shortcuts at x1 (p1-p6): INAR(10) drho +0.18 / -0.07 / -0.04 / +0.29 / +0.22 / +0.20 (dA 0.23 / 0.38 / 0.06 / 0.32 /
  0.34 / 0.37); smoother+INAR w=5 drho -0.40 / -0.53 / -0.57 / -0.25 / -0.44 / -0.31; w=15 dA >= 0.21 everywhere;
  #381730 reference on bar-jittered times dA 0.15 / 0.27 / 0.055 / 0.18 / 0.072 / 0.24, drho +0.09 / -0.01 / -0.03 /
  +0.21 / -0.05 / +0.19. Weak spots: the strongly diagonal p3 (INAR 0.061, jitter 0.055) and p5 (jitter 0.072).
- Rate x5 (5-9 trades per minute and instrument): reference p1 dA 0.050 / 0.044 / 0.069 (3 replicates, drho +0.05 /
  +0.004 / +0.07), p2 0.124 (converged; started at the truth it reaches the same optimum: genuine estimator error,
  direction leak into the reverse entries), p3 0.051, p4 0.037 but drho +0.135, p5 0.115 / drho +0.093 / df 0.148.
  INAR at x5 is worse (p1 drho +0.36): the level variance grows with the square of the rate.
- Rate x8: p1 dA 0.092 / 0.089 (no better than x5): at high rate the level variance dominates; the information is
  limited by the number of level regimes, not by the event count. Next: 60 sessions (cost of the reference grows
  only through the per-block solves).
- p4 is ill-posed for rho: its {0,2} block is triangular with equal diagonals (defective double eigenvalue), so rho
  moves like sqrt(error of the zero entry) (exact-time reference: dA 0.011 but drho +0.046). Hidden specs must have a
  simple, well-conditioned leading eigenvalue (eigenvalue condition number bounded).

### 3f. Probe 1, continued: 60 sessions (2026-11-09)

Reference at x5 rate and 60 sessions (one realisation each, rep 1 for some): p1 dA 0.048 / 0.028, p2 0.056 / 0.036,
p3 0.028, p5 0.043 / 0.052 (df 0.105 on rep 1: two entries of one row -0.05 each), p6 0.018 (drho +0.057, its
rho is sensitive). Fit time 80-270 s on one loaded core. The shortcut biases are structural (at 20 sessions 0.15-0.45,
they do not shrink with more data). **GO**: 60 sessions, about 5-9 trades per minute and stock.

## 4. Build (2026-11-09)

- Name `turing/minute-bar-cascades`, statistics. Files: `bars.csv` (session, minute, count_0..2; rows only for
  recorded minutes), hidden files `hidden_bars.csv`, truth `tests/data/ground_truth.json`.
- Specs: 3 dev + 6 hidden, hand-designed (`tests/generate_data.py`), rates set by target mean rates
  (m = (I - A) lam), every spectral radius well conditioned (gap to the second eigenvalue >= 0.14, eigenvalue
  condition number <= 2.3; `dev/task-404499/design/spec_check.py`): the earlier bench sets p4 / p6 had rho moving
  like the square root of an entry error.
- Reference `solution/estimate.py`: the prototype (moments.py + grad.py) in one file, one start, L-BFGS-B with the
  exact gradient, restarted from its best point until a round gains < 0.01 (a calibration fit had stopped after 15
  iterations at the stability barrier), time guard 480 s.
- Kernel class narrowed (before any shipped file existed) from c 1-10 s / gamma 0.4-0.9 to c 1-5 s / gamma 0.5-0.9
  after the first calibration round (wide kernel, `calib/old_calib_runs_wide_kernel.jsonl`, 13 fits): heavy
  tails (gamma 0.4, c 5-9 s) put a quarter of the triggering beyond one minute, where it looks like level
  persistence; the reference then missed a diagonal entry by 0.126 on dev spec 3. The narrower class keeps most
  triggering within one minute (the crux) and separates it from the level (lags >= 2 minutes).
- Stated ranges widened for margin: d 2.5-9 (generated 3-8), k -0.6-1 (generated -0.5-0.8), level dwell 7-20 min
  (generated 8-19.2), sigma 0.45-0.75 (generated 0.50-0.70).
- Correct alternatives: `solution/evidence/twoexp_comparator.py` (level autocovariance a free two-exponential
  mixture instead of the stated single exponential; rest shared with the reference) and
  `solution/evidence/wide_block_variant.py` (the reference with blocks 40 / stride 25, KC 50, 27 knots: not
  independent).
- Controls: `solution/evidence/shortcuts.py` (inar, smoother_inar w5 / w15, nolevel, session_level, jitter381730,
  smoother_w2 / w6 = dev/shared/smoother_core.py with this task's kernel bounds), `solution/evidence/controls.py`
  (baselines, exploits, isolation probes), drivers `dev/task-404499/run_science_controls.py` (compute once, replay)
  and `dev/task-404499/run_controls.py` (real verifier image).
- Calibration `dev/task-404499/calibrate.py`: fresh seeds (spec seed + 100000 r), 8 per hidden spec, 4 per dev
  spec, the reference; 3 per hidden spec for the comparator.

### 4a. instruction.md: drafted by Claude (memory `claude-drafts-instructions`), every sentence to disclose

All sentences of `tasks/task-404499/instruction.md` were drafted by Claude in this session (2026-11-09). The
contract sentences (execution limits, sandbox, reset, package list, pass/fail sentence, last line) follow the
fixed wording of CLAUDE.md and of the template tasks; the data, model and output paragraphs are new text for this task.

### 4b. Physical premise (CLAUDE.md check-10 rule: read-only strict reviewer before data generation), 2026-11-09

- Round 1 (stock story, three thin small caps, vendor one-minute bars): **FAIL**. No common market / sector factor in
  activity (independent levels let the cross entries absorb co-movement), cross-excitation among comparable thin
  stocks too strong (rings of 0.40 vs diagonals 0.1), vendor bars cannot merge an order's prints, vendors backfill
  outages, no day-to-day variation, responders named (HFT) act at microseconds while c >= 1 s.
- Decision: **cross-domain re-story** (approach B of the brief): errors originated by three services of an online
  brokerage's order pipeline (gateway, risk check, router) during market hours, per-minute error counters only.
  Directional cross-excitation through retries and re-submissions is natural there, retry delays of seconds with a
  heavy re-submission tail fit the kernel, and per-minute counters are the standard monitoring product. **Level model
  extended** (generator and reference): L_i = F M(t) U_i(t), a shared day factor, a shared traffic regime (Markov
  jumps, dwell 30-80 min) and a per-service health regime (dwell 8-19 min); the reference's level covariance is now
  the full cross-service closed form (validated against 1500 simulated sessions:
  `dev/task-404499/design/validate_moments_h2.txt`, model and empirical lag covariances agree within sampling error).
- Round 2: **FAIL**: counting semantics (one failed request counted at every hop), outages 5-10 % of minutes
  implausible, Prometheus counters do not lose counts, per-service profiles for one order flow, profile depth up to
  8 (open/midday 5-7x), 24/7 brokerages, citations. Data changes: outages 1.5-3 %, one profile per dataset with depth
  2.5-5 (stated 2-6) and skew -0.5..0.3 (stated -0.7..0.5).
- Round 3: **FAIL, wording only**: timeouts counted under the called service's code, upstream excitation through
  the gateway's own checks, no queue release spike, unreplicated metrics store, clock-minute stamps.
- Round 4: **PASS** (minor wording applied). Premise table draft 4: `dev/task-404499/design/premise_table_draft.txt`;
  the README table must quote the figures measured on the shipped files and state the approximations (no timeout
  mode, Poisson children, back-off independent of the retry generation) with their sizes.
- The calibration was restarted after each data change (rounds 1 and 2); only the final round is used.

### 4c. Calibration, controls, validation (2026-11-09)

- Fit rule fixed before the final calibration: a second L-BFGS-B round only after an abnormal or very early (< 50
  iterations) stop; later rounds only crawled along the flat day-factor / slow-regime direction (trace of one fit:
  392 extra iterations for 0.43 in the objective, A moved < 0.004; `dev/task-404499/design/trace_d2r4.txt`).
- Comparator reduced to two free time scales without a constant (6 level parameters): the 10-parameter version ran into
  the 480-s guard.
- Final calibration (`dev/task-404499/calib/calib_runs*.jsonl`, `calib_table.py`): 48 reference + 18 comparator fits of
  the hidden specs, 12 reference fits of the dev specs, all within the tolerances. Rule: smallest multiple of 0.01 >=
  1.25 x worst error of the two correct estimators over the 66 hidden-spec fits: **A 0.15, rho 0.13, f 0.17**.
  The worst errors (0.12 / 0.10 / 0.14) are the information limit of minute counts at 60 sessions (refits from the
  truth reach the same optimum, `design/refit_from_truth.py`); more sessions would not fit the 600-s limit.
- After the calibration the reference was restructured twice without changing its arithmetic (level covariance as
  shared + specific parts: objective identical, gradient 1e-10; block terms and gradient directions on two threads:
  objective 6e-11, gradient 3e-15, deterministic). The calibration is reported for the earlier build (README says so).
- Shipped data generated after the calibration, from the pre-registered seeds; `ground_truth.json` then regenerated
  inside the verifier image (the Windows numpy build differed in the last bit of one spectral radius and in the 16th
  digit of kernel diagnostics); regeneration in the image is now byte for byte (sha256 b6b6b03d...).
- Science controls on the shipped files (computed once, replayed): inar 0.57-0.64 / rho 0.37-0.52; smoother + INAR w5
  0.26-0.42, w15 0.23-0.36; nolevel 0.41-0.54; session_level 0.29-0.40. The #381730 reference on jittered times did not
  finish one file in 28-31 minutes (two attempts, `evidence/science_controls_log.txt`); the event-time smoother was not
  run (same pair loops). Reference on the shipped files: worst 0.063 / 0.054 / 0.090.
- Real verifier image (2 CPUs, 4096 MB), 26 controls all as expected (`control_results.json`), each 28 CTRF records with
  28 distinct names; correct alternatives live: twoexp reward 1 in 1241 s (distance from the reference 0.005), wide_block
  reward 1 in 1687 s (distance 0.043); fault probes (exit 2 / 124 / 143 / 137, reward 0), read-only probe PASS,
  offline oracle exit 0 in 724 s with the artifact identical to solution/estimate.py.
- Not run (author's decision): blind / model trials.

### 4d. instruction.md disclosure (all drafted by Claude, 2026-11-09)

Every sentence of `tasks/task-404499/instruction.md` was drafted by Claude (memory `claude-drafts-instructions`):
the data paragraph (sessions, schedule, regular-session-only pipeline, deployments outside sessions, load below
capacity), the file paragraph (columns, minute convention, counting rule with returned errors and timeouts, outages
of the unreplicated metrics store), the model paragraph (Hawkes kernel, retries and re-submissions, stated kernel
ranges 1-5 s / 0.5-0.9), the background paragraph (shared profile family with ranges 2-6 / -0.7-0.5, the three-factor
level F M U_i with its laws and ranges), the outage sentence, the deliverable and output paragraph, the execution
contract (dataset sizes 400,000-455,000, limits, sandbox, reset, exit status, read-only paths), the package sentence,
the tolerance sentence (0.15 / 0.13 / 0.17), the pass/fail sentence (variant 13) and the last line. Wording fixes from
make_upload: "hidden activity level" -> "unobserved activity level", "US" -> "United States".

### 4e. Self-review fixes and the hidden_5 / hidden_6 redesign (2026-11-09)

- Self-review (REVIEW_CHECKS pass before upload) found that one constant answer (0.15 everywhere, f = 0.45) met every
  bound of the old hidden_5 and the spectral-radius bound on every hidden file. Fix decided on the constant answer only,
  not on an estimator result: hidden_5 and hidden_6 re-specified (`tests/generate_data.py`, same seeds 4905 / 4906):
  hidden_5 A = [[.50,.10,0],[.35,.30,0],[0,.30,.25]] (rho 0.612), hidden_6 A = [[.10,0,.25],[.05,.12,0],[0,.20,.06]]
  (rho 0.231). The constant answer now fails every hidden file (`evidence/spec_check.txt`: entry error >= 0.25 on
  hidden_1-5, radius error 0.219 on hidden_6). The old calibration rows of hidden_5 / hidden_6 are archived in
  `calib/*_old_h5h6_specs.jsonl` and no longer used; old science-control parts in `evidence/science_parts_old_h5h6/`.
- Recalibration of the two new specs: 8 reference + 3 comparator fits each (4 processes x 2 threads on 4 cores; 5 of
  16 reference and 1 of 6 comparator fits hit the 480-s guard, all within the tolerances). Rule over the 66 hidden-spec
  fits: A 1.25 x 0.1192 -> 0.15, **rho 1.25 x 0.0824 -> 0.11** (was 0.13; the old hidden_5 set it), f 1.25 x 0.1356 ->
  0.17. TOL_RHO, the instruction, the README and the docstring rule updated.
- Data regenerated inside the verifier image (`dev/task-404499/regen_ship.sh`): only hidden_5, hidden_6 and
  `ground_truth.json` changed (dev files byte-identical); regeneration byte for byte, ground_truth sha256 ab60b4cb...
  New hidden sizes 403,642-458,225 recorded errors.
- Other review fixes: the instruction now states every entry of A <= 0.6 and the spectral radius <= 0.7 (input-domain
  coverage), rows sorted by session and minute, outages at least 3 minutes apart; README premise rows (fast-fail
  sub-second retries), session-bootstrap standard errors in `data_plots.txt`; the event-time controls (#381730 EM on
  jittered times, pooled smoother w2 / w6) now graded live in the verifier image instead of "not graded".
- Instruction sentences changed in this step (all drafted by Claude, to disclose): the tolerance sentence (0.13 -> 0.11),
  the size sentence (455,000 -> 460,000), the bounds sentence on A and its spectral radius, the sorted-rows clause, the
  outage-spacing clause.

### 4f. Final validation on the final images (2026-11-09)

- Controls (30, `evidence/control_results.json`, merged by `merge_controls.py`): every one gives its expected reward.
  Live event-time controls score 0 (#381730 EM: killed by the Docker VM's OOM killer at about 40 s per file; smoother w2:
  600-s timeout on 5 files, OOM on hidden_2; smoother w6: timeout on all 6).
- **Docker VM caveat:** the WSL VM here has 4 CPUs but only 1.9 GB of memory (below the task's 4096 MB). The first `twoexp`
  run was OOM-killed on hidden_1 (exit -9) while the EM ran in the other stream; rerun alone next to the low-memory
  smoother: reward 1 in 1361 s. The failed run is kept in `evidence/logs/controls/twoexp_first_run_vm_oom/` and disclosed
  in the README. Never pair a memory-hungry control with an alternative or a determinism run on this machine.
- Alternatives live: twoexp reward 1 (worst 0.062 / 0.037 / 0.094), wide_block reward 1 (1920 s).
- Offline oracle: exit 0 in 795 s, artifact identical to `solution/estimate.py`.
- Five verifier runs (stream A, sequential): reward 1 in all five, 28/28 CTRF records each, 1097-1482 s.
  `diagnostics.json` byte-identical in runs 1, 2, 3, 5 (sha256 50853a262be6e598...); run 4 differs on hidden_2 only, by at
  most 3.4e-5, because the reference stops at its 480-s time guard there (481 s in `oracle_answers.json`). Stated in the
  README; not fixed (a deterministic stopping rule would need recalibration and new runs). **Author decision pending**:
  CLAUDE.md asks for identical `diagnostics.json`; the rewards and CTRF outcomes are identical.
- Isolation check C on the final image: ALL PASS. Fault probes and regeneration: unchanged, pass.
- `compare_runs.py` fixed (alternative names twoexp / wide_block, oracle_answers path, per-run difference report).
- `python tools/make_upload.py --check 404499`: OK. Zip built after this entry; not uploaded.
