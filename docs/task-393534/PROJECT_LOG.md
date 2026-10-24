# Task #393534 — ticket-queue-lost-demand-latent-arrivals (PROJECT_LOG)

The platform id #393534 held an earlier task (smFRET photon kinetics, built 2026-10-23 and deleted from the repo by the
author on 2026-10-24, commit ac129fa, before any upload). The id is reused for this new task; nothing of the deleted
task (design, generator, estimator, instruction) is reused.

## 1. Brief and origin (2026-10-24)

Author's brief: study the approved public task
`tasks/mathematical-sciences/applied-mathematics/rbc-temperature-inference` (harbor-framework/terminal-bench-science)
as design inspiration only (it may be easier for current models than when it was approved), then build a materially
harder, original PhD-level task in mathematical-sciences: a program graded on 4-6 held-out datasets, ground truth
independent of the oracle, every tolerance stated and justified by an exact calibration rule, an Identifiability
paragraph, negative controls through the real verifier image including the strongest generic method, "Not run:
trials" recorded. No model or blind trials (credits exhausted). Never use the rejected tasks #382828, #382838,
#392871. Mid-session (author): maximum parallelism, all four cores free, clear stale jobs of other sessions (none were
running: no Python/Harbor process, no Docker container).

The brief's closing line names #393545; the header and the first sentence name #393534. #393545 holds another
work-in-progress task (employment panel), and #393534 had just been freed, so this task is built as #393534 and
#393545 was not touched.

What the reference task does (README read 2026-10-24 from `dev/shared/repo_audit/readmes/`): it infers the
temperature field of turbulent Rayleigh-Benard convection from sparse particle velocities; temperature enters the
data only through the buoyancy term, which leaves its mean profile undetermined (a gauge), and the fit must be
anchored by a physical relation (Nusselt from Rayleigh) that the loss itself never asks for; the deliverable is one
output array graded by twelve deterministic gates.

Taken from it, at the level of principle only: **the scored quantity is never observed and enters the data only
through a coupling that leaves it confounded with something else; a fit that ignores the confounding converges and
looks fine, and the anchor that resolves it has to be recognised.** Everything else differs (science, data,
deliverable, scored quantities, pass rule, generator, oracle).

## 2. Design

A multi-counter service centre (post office, licensing office) works with tickets. The log has one row per ticket:
day, ticket number, time taken (join), time called, service end (empty for a no-show), served flag; plus the staffing
roster (counters open, by two-hour block) and the opening length. Arriving customers who find every counter busy look
at the waiting room and either take a ticket or walk away; walk-aways are never recorded. Ticket holders who lose
patience leave, but their ticket stays outstanding until called (recorded as a no-show at the call).

Scored per dataset: `lost_share` = realised (walk-aways) / (all arrivals) over the logged days, and the joining
probabilities b(2), b(6) with 2 and 6 customers physically waiting.

Cruxes, each biasing the natural method by construction:

1. **Latent arrival intensity with selection (default attractor).** lambda(t) is a latent, exogenous,
   piecewise-constant process of unstated form. Long queues occur when lambda is high, so the ticket rate at long
   queues over-represents high-lambda periods: every estimator with a constant, block-wise or locally smoothed
   lambda mixes the drop in joining with the drop in demand. Prototype (no reneging, 25 days): constant lambda
   lost-share error -0.16, two-state chain -0.11, blocks of 1-30 min -0.21..+0.82, kernel smoother 1-8 min
   -0.18..+0.35, while a 6-state latent chain got +0.008.
2. **Unrecorded abandonment times (hidden state).** Customers count the people physically present; a no-show's
   departure time is never recorded, so the true queue N is latent whenever a pending no-show exists, while the
   displayed count (tickets outstanding) over-counts. Prototype with the true count known: b(6+) errors of the
   displayed-count fit +0.15..+0.42; with the latent-chain fit on the true count +0.07 or less.
3. **Weak identification of demand during congestion (anchor).** In a congested period the ticket rate is
   lambda * b(N): a higher lambda and a lower b fit equally. What anchors it: a customer who finds a free counter
   always joins (b = 1 there), lambda is exogenous and persistent, and the staffing roster varies independently of
   lambda (well-staffed blocks show demand without a queue). Prototype without a roster: even the exact maximum
   likelihood with the true number of levels missed lost_share by +0.06 on 10k tickets; with the roster and 2.3x
   the traffic (below) the reference is accurate.

Reference (`solution/estimate.py`): two stages. (i) Patience law by the current-status NPMLE (isotonic regression of
the no-show indicator on the wait). (ii) Exact likelihood of the ticket-taking process over 15-second steps with the
latent state (lambda state of a K = 5 Markov chain, subset of pending no-shows already gone); the subset is
enumerated, pending no-shows leave the set at the low end and enter at the high end (calls in ticket order), their
departure times drawn from the patience law conditioned on leaving before the call. Maximised by L-BFGS with the
exact gradient (posterior expectations from the same recursion), two starts. lost_share = posterior expected
walk-aways / (that + tickets).

## 3. Similarity check (official repository, 71 tasks, index of 2026-10-24 in `dev/shared/repo_audit/index.json`)

Nearest candidates and why this task is materially distinct:

- `rbc-temperature-inference` (applied-mathematics, the inspiration): continuum data assimilation of a convection
  temperature field from Lagrangian velocities; output a gridded field; gates on relative L2 errors and PDE
  residuals. Here: a stochastic service system, latent point-process intensity, unrecorded customers; a program run on
  held-out logs; three scalars graded by absolute error. No shared objective, data, model, generator, oracle,
  instruction wording or pass rule.
- Operations-research tasks `noisy-blackbox-optimization`, `energy-routing`, `linked-cell-suppression`,
  `certified-sparse-regression`, `regularized-game-proof`: optimisation and certification problems; none infers
  queueing behaviour or demand from logs.
- Statistics tasks `highdim-mediation-debiasing`, `small-area-equivalence`, `symbolic-regression`: cross-sectional
  causal / small-area / regression problems; no point processes, censoring or latent dynamics.
- `traffic-flux-inversion`, `koopman-mfg-id`, `ode-law-discovery`, `sparse-network-assimilation`: continuous
  dynamical inverse problems on fields or ODEs.
- `foraging-cognitive-model`, `longitudinal-clinical-agent`: behavioural / clinical modelling of individuals, not
  population arrival and abandonment processes.

No listed task estimates lost demand, balking or reneging, uses queue or ticket logs, or infers a latent arrival
intensity. Within this repository, the principle "a persistent latent process of unstated form, integrated out by
forward-backward" also underlies #381730/#390027/#393474/#393545 (other sciences, data and targets); none is a
queueing task, and the second crux (unrecorded abandonment times making the controlling state latent) and the
roster anchor are new. Only the shared verifier scaffold (isolation, network filter, package allowlist, contract)
is copied, from #393545.

## 4. Build record (2026-10-24)

- **Prototype 1** (`dev/task-393534/proto/`, observable queue, 25 days, ~14k tickets): a 6-state latent chain got
  lost_share +0.008 and b within 0.03; constant intensity -0.16, 2-state chain -0.11, blocks 1-30 min
  -0.21..+0.82, kernel smoother 1-8 min -0.18..+0.35. But the smoother at 2.5 min passed on a Markov-regime set
  (L +0.003, b within 0.04): crux 1 alone is beatable by a tuned smoother, so crux 2 was added.
- **Reneging with true-count balking** first showed no effect (patience 10 min against waits of 1-3 min: 79 no-shows
  in 14k tickets). At realistic scales (patience comparable to waits) the displayed-count fit missed b(6+) by
  +0.15..+0.42 with the true count known.
- **Weak identification**: with ~10k tickets even the exact MLE with the true number of levels missed lost_share by
  +0.06 (a higher peak intensity trades off against a lower b). Fixes: a staffing roster varying independently of
  demand (two-hour blocks), 2.3x the traffic at the same step count (cost depends on steps, not tickets), 45-60
  days. Replicates of the 8-level walk at 40 days still showed SD 0.016 (L) / 0.04 (b2): the walk was coarsened
  to 5 levels for the hidden sets.
- **Reference speed**: per-evaluation 0.17 s (96k steps); L-BFGS needs ~500 evaluations per start; the two starts
  run in two threads (Numba nogil); emissions exponentiated once per (state, number gone). A K=6 chain gave the
  same estimates as K=5 (the extra state collapses). Numerical underflow in the forward pass (division by zero in
  a line search) fixed by a log-space fallback.
- **Reneging strength on the final scale**: with 4-6 % no-shows the displayed-queue fit moved b(6) by only ~0.05
  beyond the reference; patience medians were shortened ~2.2x (7-12 % no-shows). hidden_5 then had up to 12
  pending no-shows at once (mean 5.9 subsets per step, the fit too slow); its patience (and dataset_3's) was
  lengthened to median 6.5 min (mean 3.6 subsets, max 11). Each dataset has its own seed, so the other files did
  not change.

## 5. Final data, calibration and controls (2026-10-24)

- Hidden datasets (tests/generate_data.py, seeds 7201-7206): regimes (3 levels), calm/wave alternation (gamma
  durations), semi-Markov with lognormal holding times, slow factor x fast factor, 5-level birth-death walk, spiky
  3-level regimes; balking logistic / geometric / linear / step; patience lognormal / mixture / Weibull / gamma;
  45-60 days, 25,098-37,311 tickets, 7-12 % no-shows. Development datasets 5101-5103 (regimes, waves, walk).
- Reference / comparator errors (estimate - truth) on the six hidden datasets (final data): worst |error| lost_share
  0.020 / 0.033, join 0.043 / 0.083 (comparator, b(6), hidden_4). Tolerance rule: smallest multiple of 0.01 >= 1.2 x
  the largest error of the two correct methods -> TOL_LOST 0.04 (1.2 x 0.03292 = 0.03950), TOL_JOIN 0.10
  (1.2 x 0.08263 = 0.09916) (solution/evidence/calibration_table.txt). TOL_JOIN was 0.06 before hidden_4 was re-made;
  the rule, applied to the final data, gives 0.10, and every graded record uses 0.04 / 0.10.
- Science controls (computed once outside the verifier, graded by replay), datasets failing at 0.04 / 0.10:
  constant_rate 6/6, smoother_15 6/6, smoother_5 5/6 (the strongest generic method), two_state 4/6,
  displayed_queue 3/6 (b(6) +0.11..+0.22). Every one scores reward 0.
- Tolerances were first written as 0.03 / 0.10 (placeholders); stream B was stopped and restarted after the fix so
  that every graded record uses the final verifier (0.04 / 0.06).

## 6. AI-assistance disclosure

instruction.md, README.md and all code were drafted by Claude when the author asked for the task to be built end to
end (CLAUDE.md says the author writes instruction.md). The author should review or rewrite instruction.md and must
disclose the AI drafting in the submission form. The binary-result sentence is variant 12 (the form that passed every
dimension on #393545, AR 2026-10-23, per the ledger in tools/make_upload.py).

## 7. Not run

- Not run: trials (author's decision: no blind or model trials; credits exhausted). pass5 robustness is unproven by
  trials; the evidence is the verifier-graded controls.
- Not run (time, per docs/EVIDENCE_BUDGET.md): local Harbor runs, fresh-seed calibration replicates, profile-likelihood
  scans of the scored quantities (the two-estimator agreement is the identifiability evidence; risk noted: b(6) on
  hidden_6 rests on 64 tickets taken at six displayed waiting).

## 8. Late fixes (2026-10-24, before the final verifier runs)

- **Instruction claim checked against the generator:** "every value lambda takes lasts at least 2 minutes" was false
  for the slow x fast factor form (a fast change shortly before a slow change gave a product value shorter than 2
  minutes). Fixed in the generator (a change due within 2 minutes of the previous one waits) and asserted for every
  dataset; only hidden_4 changed.
- **Contract sentence:** the verifier rejects join_6 > join_2; the instruction now states it (A2.1: every gating
  check named). It also states that open_minutes is 600 in every dataset and that staffing changes only at multiples
  of 120 minutes (C2.0: input fields that do not vary are fixed in the instruction).
- **hidden_4 re-made more informative:** after the dwell fix the reference missed b(6) by +0.098 on the new
  realisation (it had -0.007 on the old one): b(6) of the steep step balking function was weakly determined (368
  tickets at six displayed). Per the repo rule (change the data, never the tolerance): 60 days, 3-counter blocks 60 %
  of the time, step decay 0.78 (b(6) = 0.456); 503 tickets at six displayed. All its fits recomputed.
- **WSL hang (WSAETIMEDOUT)** with two verifier streams plus four local fits in the 2 GB VM: wsl --shutdown, Docker
  Desktop restarted; the final streams ran with no local fits beside them.
- **Stale comparator record:** a comparator fit launched on the previous hidden_4 survived the stop (Windows venv
  launchers spawn a child interpreter) and finished after the file was replaced; timed_compute.py hashed the input
  after the fit, so the old-data answer carried the new file's hash. Fixed (hash before the fit, assert unchanged
  after); both hidden_4 comparator records discarded (kept in dev/.../logs/comparator_prev_h4.txt) and the fit re-run.

## 9. Final state (2026-10-24 18:45)

- Verifier image (final tests/, TOL_LOST 0.04, TOL_JOIN 0.10): reference LIVE reward 1 (0/27 failed; 1736 s for the
  probes and six runs, about 280 s per run against the 1200 s limit; worst errors 0.021 / 0.043); comparator 1;
  constant_rate, two_state, displayed_queue, smoother_5, smoother_15 all 0 (replayed estimates); nop, fixed_answer,
  permuted_answer, string_numbers, duplicate_key, negative_zero, crash_after_output, needs_network, unlisted_package,
  direct_dependency, read_truth, write_reward, reward_daemon all 0; state_carry and empty_workdir 1. Every control as
  expected (solution/evidence/control_results.json).
- Image checks: generator reproduces every hidden file, the truth and the development data byte for byte; the
  exit-path isolation audit passes on all five paths (solution/evidence/image_checks.txt).
- `python tools/make_upload.py --check 393534`: OK. Zip: uploads/task-393534.zip (51 files, 3.11 MB). README 106 lines
  (the controls table is 14 rows; a little above the 40-90 guideline).
- Not run: trials. Not run (time): local Harbor runs, fresh-seed replicates, profile-likelihood scans.
- After uploading run `python tools/make_upload.py --mark-uploaded 393534`.
- Author actions: review / rewrite instruction.md (AI-drafted, disclose); decide whether a profile-likelihood check of
  b(6) on hidden_4 and hidden_6 is wanted (the two correct methods differ by 0.05 on hidden_4's b(6); hidden_6 has
  only 64 tickets taken at six displayed waiting).
