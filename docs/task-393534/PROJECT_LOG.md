# Task #393534 — smfret-photon-kinetics-blinking-disorder (PROJECT_LOG)

## 1. Brief and origin (2026-10-23)

Author's brief: study the approved public task
`tasks/mathematical-sciences/applied-mathematics/rbc-temperature-inference` (harbor-framework/terminal-bench-science)
for inspiration only, then build a genuinely different PhD-level task: a program graded on 4-6 held-out datasets,
ground truth independent of the oracle, every tolerance stated with an exact calibration rule, an Identifiability
paragraph, difficulty from hidden structure (not formatting). No model or blind trials (credits exhausted). Never
reuse the rejected tasks #382828, #382838, #392871.

What the reference task does (read 2026-10-23 from the public repository): it infers the temperature and
velocity fields of turbulent Rayleigh-Benard convection in a thin slab from sparse noisy Lagrangian particle
velocities (temperature never measured), extends them through the wall layers, and is graded on withheld
measurements and a reference spectral solve by twelve deterministic numpy gates (relative L2 errors, divergence,
boundary-layer and heat-equation residual checks). The deliverable is one output array, not a program. Its core
difficulty: the scored quantity (temperature) is never observed and is reachable only through the physics that
couples it to what is observed.

What is taken from it as inspiration only: **infer a latent physical quantity that is never measured, through the
physics that couples it to what is measured**, graded deterministically against a truth the oracle does not
produce. Everything else differs (science, data, deliverable, scored quantity, pass rule, generator, oracle).

Mid-session facts from the author (2026-10-23): the platform id is **393534**; **both pass5 models solved #393492
v2** (a stated model plus a hidden patient-level mixing distribution fitted by a nonparametric mixture). The first
design considered here (motor-protein run lengths with a hidden joint law of velocity, off-rate and label number,
solved by a grid NPMLE) had exactly that structure and was dropped before any code was written.

## 2. Design

Single-molecule FRET (smFRET) of surface-immobilised, donor/acceptor-labelled molecules under continuous donor
excitation; photon-by-photon records (arrival time to 1 us, detection channel). Scored: the two conformational
interconversion rates of the molecule, high-FRET -> low-FRET `k_HL` (constant) and the TIME-AVERAGED low -> high
rate `k_LH` (modulated). Three cruxes, each biasing the natural method by construction:

1. **Photon-level kinetics (default attractor: binning).** Conformational dwells (0.5-3 ms) contain only 5-40
   photons; binned HMMs merge and miss transitions.
2. **Acceptor blinking with memory (product structure).** The acceptor goes non-emissive at random (bright periods
   exponential) for dark periods of an UNSTATED law; blinking is independent of the conformation, which keeps
   evolving unseen during a dark period. A two-state photon-by-photon model reads dark periods as low-FRET visits;
   a generic three-level model (H, L, dark fully connected) forgets the conformation across a dark period.
3. **Dynamic disorder of unstated form on k_LH only.** k_LH(t) = k_LH0 Z(t), Z a slow hidden per-molecule process
   with stationary mean 1, independent of everything else. Time spent in L is selected towards low-Z periods (a
   molecule leaves L faster when Z is high), so every constant-rate estimate of k_LH is a time-in-L-weighted,
   harmonic-type mean: a Jensen gap that more data does not remove. Per-molecule (no sharing across molecules),
   so pooled smoothing over molecules cannot recover it.

Reference: exact photon-by-photon likelihood on the product chain (conformation x Z levels) (x) (acceptor bright,
two dark phases), Z on a fixed level grid with free weights and a redraw kernel, maximised by L-BFGS with an exact
adjoint gradient (forward-backward through the tick-power table plus the adjoint Frechet derivative of expm).

## 3. Similarity check (official repository, 71 tasks listed 2026-10-23)

Task list read from `harbor-framework/terminal-bench-science/tasks/*/*` (5 domains, 20 categories, 71 tasks).
Nearest candidates and why this task is materially distinct:

- `rbc-temperature-inference` (applied-mathematics, the inspiration): continuum PDE data assimilation of turbulent
  convection fields from particle velocities, output a gridded field, gates on relative L2 errors and PDE
  residuals. Here: discrete-state stochastic kinetics of one molecule from photon colours, output two rate
  constants of a program run on held-out photon streams, gates on log-ratio error. No shared objective, data,
  model, generator, oracle or pass rule.
- `foraging-cognitive-model`, `eeg-erp-recovery`, `qsm-reconstruction`, `mri-harmonization` (neuroscience):
  behavioural model fitting / signal recovery / image reconstruction, no single-molecule photophysics.
- `koopman-mfg-id`, `ode-law-discovery`, `symbolic-regression`, `inelastic-constitutive-discovery`: law or
  operator discovery from trajectories; here the model class is stated and only the form of two nuisance
  structures is hidden; the target is two kinetic rates.
- `spin-glass-groundstate`, `frustrated-heisenberg-nqs`, `leaky-bloch-meep` (physics): computational physics of
  many-body / photonic systems, unrelated.
- `variable-star-vetting`, `tess-transit-vetting` (astronomy): photometric time-series classification, not
  photon-by-photon hidden Markov kinetics.
- `protein-active-learning`, `cell-lineage-reconstruction`, `ambient-rna-correction` (biology): sequence/genomics
  pipelines, no fluorescence kinetics.

No listed task scores kinetic rates, uses photon-arrival data, FRET, blinking, or hidden Markov inference.
Within this repository, the family that broke both pass5 models (#381730, #390027, #393474: a hidden persistent
latent process of unstated form) inspired crux 3 at the level of principle only; the science, data, model,
likelihood and code are new.

## 4. Build record (2026-10-23)

- **Prototype** (`dev/task-393534/proto/`): generator + exact photon-by-photon likelihood. On one 300k-photon
  dataset the full model recovered k_HL, k_LH = 0.8, 0.8 to 0.803, 0.812, while the shortcuts were off by
  -0.37/-0.59 (no disorder), +0.22/+0.23 (no blinking), -0.12/-0.37 (two-state), -0.08/-0.39 (generic
  three-level). Observed-information SE at 300k photons: 0.03-0.05, too wide; data raised to ~80 molecules x
  600 ms x 10-16 photons/ms (0.54-0.75 M photons per dataset) and the modulation slowed (corr(2 ms) >= 0.887).
- **Speed**: numerical gradients took 295 s per fit; an exact adjoint gradient (checked against central
  differences, agreement ~1e-6) brought it to 92 s, and a three-stage fit (no modulation; full model on a third of
  the molecules; full model) to 240-330 s per hidden dataset on 2 threads. A transposed-layout kernel was tried
  and was slower; dropped.
- **Model choices measured**: K = 6 levels changed nothing (seed noise dominated); free (fitted) level
  positions made hidden_4 worse and slowed the fit to 420-500 s, dropped; adding nearest-neighbour moves
  (Metropolis rates, w stays stationary) to the redraw kernel reduced the hidden_2 (gradual birth-death
  modulation) error from -0.103 to -0.080, kept.
- **Comparator** diverged (expm overflow) on hidden_4 without bounds; bounds [-12, 9] on every log-rate/logit
  and a non-finite guard added (comparator only; the reference never approached them).
- **empty_workdir control** first failed for a harness reason: importing numba with cached functions creates
  NUMBA_CACHE_DIR, which the verifier places in the working directory, before the control's check ran; the
  check is now the entry file's first statement (expected 1, reward 1).
- **Smoother controls**: the per-window fixed-effects k_LH (photophysics from the no-disorder fit) brackets the
  truth on hidden_1 (W = 25 ms +0.12, 50 ms -0.25), and its k_HL inherits the no-disorder bias (-0.63). An
  EM-style version (global k_HL re-fitted) at 35 ms: k_HL -0.33 / -0.17, k_LH +0.11 / -0.12 (hidden_1, 2).
  The strongest version (window_full: every global parameter re-fitted given the windows) was added.

## 5. AI-assistance disclosure

instruction.md, README.md and all code were drafted by Claude when the author asked for the task to be built end
to end (CLAUDE.md says the author writes instruction.md). The author should review or rewrite instruction.md and
must disclose the AI drafting in the submission form.

## 6. Not run: trials (author's decision)

No blind or model trials (credits exhausted). pass5 robustness is unproven by trials; the evidence is the
verifier-run controls.

## 7. Final state (2026-10-23 15:34)

- Tolerances (rule in README): k_HL 0.12, k_LH 0.17; identifiability term binds for both. 20 calibration fits of
  the two correct estimators, worst errors 0.072 / 0.092. Profile likelihood: 20 points, minimum drop 3.14.
- Verifier-graded controls: oracle 1, comparator 1, isolation probes 1; every crux shortcut, the local smoother
  (25 and 100 ms), fixed answer and all exploits 0. Not graded (time, author asked to speed up): window_em at all
  widths, window_fe 50/200; window_em_35 and window_full_25/35/50 screened outside the verifier
  (smoother_screen.jsonl). window_full_35 passes hidden_2/3/4 and fails hidden_1 and hidden_5: the closest any
  non-reference method came.
- Not run: model/blind trials (author's decision), local Harbor oracle run (time).
- Zip: uploads/task-393534.zip (38 files, 16.6 MB), `make_upload.py --check 393534` OK. After uploading run
  `python tools/make_upload.py --mark-uploaded 393534`.
