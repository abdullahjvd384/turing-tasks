# Task #392739 — PROJECT_LOG

The platform id #392739 held an earlier task that the author deleted (commit d0ac437, 2026-10-25). The id is reused;
nothing of that task (design, generator, estimator, instruction, evidence) is reused. The rejected tasks #382828,
#382838 and #392871 were not consulted. The verifier scaffold (isolation, no-network filter, package allowlist,
reward handling, exact JSON parsing) is copied from #393492 (current scaffold, passes every `make_upload` rule),
which itself descends from #393474 / #393534.

## 1. Brief (2026-10-25)

Author's brief (pasted prompt): study the approved public task
`tasks/mathematical-sciences/applied-mathematics/bie-rank-structured` (harbor-framework/terminal-bench-science) as
inspiration only, then build an original, research-level task in mathematical-sciences (statistics,
applied-mathematics or operations-research) that is substantially harder: a program graded on 4-6 held-out datasets,
ground truth independent of the oracle, deterministic grading, every tolerance stated with an arithmetically exact
rule, an Identifiability paragraph, the evidence budget of `docs/EVIDENCE_BUDGET.md` (README of about 40-90 lines;
science controls computed once outside the verifier and graded in the verifier image by replay; live runs only for
the reference and the cheap probes; no local Harbor runs; no fresh-seed replicates or profile scans unless the data
show weak identifiability), at least three complementary hardening layers, a mandatory adversarial design review, a
"Similarity check" section in this log, the exact phrase "Not run: trials" in the README, no model or blind trials.

## 2. The reference task (read 2026-10-25: README, instruction, task.toml, tests/test_outputs.py, harness.py)

`bie-rank-structured`: write `build(x, h)` / `solve(F)` for the dense collocation system of the first-kind 2D Laplace
volume integral equation on adaptive cells (N = 100k-800k). Graded on 8 sizes x 3 geometry kinds (the agent's own
potato generator plus two held-out starfish kinds, one with sheared cells and an indefinite, ill-conditioned matrix),
fresh random geometry and right-hand sides every run; every column needs relative residual <= 1e-9 (computed exactly
on 4096 random rows of K by the verifier's own operator), and the log-log slopes of setup time, solve time and memory
must be <= 1.15 / 1.15 / 1.1.
- **Crux:** rank structure with STRONG admissibility (recursive skeletonization RS-S: near field exact, far field
  compressed with proxy circles, LU because the held-out matrix is indefinite). Weak admissibility (HODLR/HSS,
  FLAM's rskelf) passes the visible potato but its setup grows like N^1.24-1.29 on the held-out starfish; FMM +
  Cholesky-HIF preconditioning stalls on the indefinite wavy starfish.
- **Likely solution strategies:** dense LU (memory wall), FFT on a lattice (memory wall), weak-admissibility
  skeletonization (the default: every recorded Opus xhigh trial wrote it), FMM + preconditioned GMRES, RS-S.
- **Held-out design:** geometry kinds the agent never sees, chosen so that a solver tuned to the visible generator
  fails a scaling or conditioning property, not a formatting detail.
- **Deterministic verification principle:** the verifier checks a hard computation cheaply and exactly with its own
  operator (residual on random rows), so no oracle output is trusted.

Principles taken (principle only): (a) a hidden low-rank structure that the correct method must exploit; (b) held-out
inputs that break the method a solver would tune on the visible examples; (c) exact, oracle-free verification against
the generating object. Everything else is different (section 3).

## 3. Similarity check

Official repository task list read 2026-10-25 (git tree API, 72 tasks). Closest tasks and why this task differs:
- `applied-mathematics/bie-rank-structured` (the inspiration): a fast direct SOLVER for a stated dense linear system,
  graded on residual and complexity slopes. Here nothing is solved: an unknown linear OPERATOR (mixing matrix) and
  its rank (number of sources) are IDENTIFIED from samples of a random vector; the score is exact source count plus
  angular accuracy of every column against the generating matrix; no timing slope, no residual. Different research
  question, scored quantity, data, pass criteria and verification.
- `applied-mathematics/koopman-mfg-id`, `ode-law-discovery`, `traffic-flux-inversion`: identification of dynamical
  laws from trajectories; here there is no dynamics (i.i.d. snapshots) and the object is a mixing matrix.
- `statistics/highdim-mediation-debiasing`, `small-area-equivalence`, `symbolic-regression`: regression-type
  inference; no latent-source separation.
- `life-sciences/neuroscience/eeg-erp-recovery`: EEG feature recovery with channel artifacts and trigger drift; no
  blind source separation, no mixing-matrix target (README read).
- A grep of every official README for "independent component analysis", "blind source", "underdetermined",
  "characteristic function", "cumulant", "overcomplete" finds no task on the topic (2 incidental word matches, in
  guided-wave-localization and spatial-cell-annotation, unrelated).
No objective, pass rule, generator, instruction wording or oracle design of the reference is reused.

## 4. Design (2026-10-25)

**Scientific problem.** Underdetermined (overcomplete) blind identification: a 5-sensor array records instantaneous
linear mixtures of r = 6-8 independent non-Gaussian sources plus spatially coloured Gaussian noise; recover r and
every mixing column (up to order and sign). Real workflow: array processing / spectrum monitoring with more emitters
than antennas, EEG/MEG and machine-vibration source separation (Comon & Jutten 2010, Handbook of Blind Source
Separation; De Lathauwer & Castaing 2008, "Blind identification of underdetermined mixtures by simultaneous matrix
diagonalization"; Comon & Rajih 2006; Yeredor 2000 for the determined case). Identifiability: Eriksson & Koivunen
2004 (and the Darmois-Skitovich / Kagan-Linnik-Rao theorem): with independent non-Gaussian sources and pairwise
non-collinear columns, A is unique up to permutation and scaling even when r > d; Gaussian noise of any covariance
does not change this.

**Hardening layers (each a construction the natural method lacks):**
1. *Source laws of unknown form, chosen so that moment methods are blind* (default-attractor crux). The textbook
   overcomplete method (FOOBI and relatives) decomposes the fourth-order cumulant tensor. Some sources have EXACTLY
   zero fourth cumulant (ternary P(0) = 2/3: third AND fourth cumulants zero; two-point law with p(1-p) = 1/6: zero
   fourth cumulant), so they are invisible at order 4 (and the symmetric one also at order 3); impulsive sources
   (Bernoulli x Student-t with nu in [4.5, 6]: finite fourth moment, infinite eighth) make every sample fourth
   cumulant erratic. The instruction states only that each law is non-Gaussian with a Kolmogorov-distance floor and a
   finite fourth moment; an agent's own simulator with the usual Laplace / uniform / BPSK sources confirms a cumulant
   method. The correct statistic is the second characteristic function at FINITE arguments, where every
   non-Gaussian law leaves a trace and the Gaussian noise drops out exactly.
2. *Overcompleteness* (algorithmic crux). r > d excludes whitening, FastICA, JADE and every determined method; the
   columns are the rank-one elements of an r-dimensional subspace of 5 x 5 symmetric matrices (generic uniqueness
   needs r <= d(d-1)/2 = 10), found by a subspace power method or by De Lathauwer's algebraic rank-one detection.
3. *Unknown source count in Gaussian noise of unknown covariance* (statistical crux). r must be decided by a test
   calibrated on the sampling noise of the statistic; Gaussian components are not sources; second-order statistics
   cannot separate the noise from the sources.
4. *Conditioning:* pairwise angles down to the stated 25 degrees, Gaussian blur of the discrete laws, unequal
   source scales; a second-stage design (lines orthogonal to four estimated columns) is what makes the reference
   accurate on the weakest sources.

**Data:** `snapshots.npy`, float32 array (400000, 5) per dataset; 3 development datasets (no truth) and 6 hidden.
**Output:** `{"num_sources": r, "mixing_columns": [[5 numbers] x r]}`, each column of norm in [0.999, 1.001].
**Pass rule:** `num_sources` = r and a one-to-one matching of returned and true columns with every angle
arccos|a_hat . a| <= TOL_ANGLE_DEG (value set by the calibration of section 6).
**Truth:** the generating matrix (`tests/generate_data.py`, seeded); nothing is estimated.

## 5. Adversarial design review (as the strongest solver)

1. *Recognise a familiar problem, apply a standard method?* "Underdetermined ICA" is recognisable; the standard
   methods are 4th-order cumulant decompositions (FOOBI, BIOME, ICAR) and, for temporally coloured sources, SOBIUM.
   Snapshots are i.i.d. (SOBIUM has nothing to use) and the cumulant route is blind to the zero-kurtosis sources and
   noisy under the impulsive ones (measured, section 6). The working route (CHF Hessians at finite arguments, rank-one
   extraction, calibrated rank test, refinement) is in the literature but niche; it is the crux, not a hidden trick:
   the class is stated, and "non-Gaussian of unknown form" includes zero-cumulant laws.
2. *Shortcut / hard-coding / overfitting?* No answer is shared across datasets (different A, r, laws, noise); a fixed
   or permuted answer fails (controls). Development data carry no truth. Sparse component analysis (single-source
   points) fails: continuous sources are never zero, so no snapshot is dominated by one source. Second-order methods
   fail (coloured noise, r > d).
3. *Ordinary cases pass, meaningful edge case fails?* The hidden suite mixes sets with and without zero-kurtosis
   sources (input-domain coverage), impulsive sources, angles near the floor, r at both ends of the range.
4. *Does the verifier distinguish the failure modes?* A missed source fails the count; a spurious one fails the count;
   a wrong column fails the angle (wrong columns are off by tens of degrees, correct ones by about 1 degree).
5. *Deeper formulation?* Considered and rejected: convolutive mixtures (identifiability too delicate for a clean
   statement), independent-subspace sources (non-identifiable rotations need a subspace score), quantised sensors
   (aliasing makes the exact correction inexact). Remaining uncertainty: a model that knows the CHF route and
   implements it carefully can pass; pass5 robustness is unproven (no trials, author's decision).

## 6. Design iterations and measurements (2026-10-25)

Prototypes (scratchpad, not shipped; the final records are in `solution/evidence/`):
1. *6 sensors, 9-13 sources, T = 300k, one-stage CHF Hessians:* the noise floor swallowed the weakest sources
   (rank under-estimated by 2-5, columns off by 5-18 deg). Overcompleteness that high is beyond the statistic.
2. *5 vs 6 sensors, 6-9 sources, T = 400k, projected sequential rank test:* 5 sensors / 6-8 sources gave exact
   counts and <= 1.8 deg on 4 of 4 sets; 6 sensors / 9 sources lost a zero-kurtosis source (67 deg). Fixed d = 5.
3. *Source families revised:* Student-t sources are almost Gaussian in Kolmogorov distance (t5: 0.013), so the
   heavy tails were moved into impulsive bursts (Bernoulli x t); negentropy was rejected as the stated floor (any law
   with an atom has infinite negentropy, so (1 - 1e-9) N(0, 1) + 1e-9 delta_0 would qualify) in favour of the
   Kolmogorov distance to the nearest Gaussian, which is robust to tiny atoms and to high-frequency wiggles.
4. *r = 8 with 5 sensors:* the 8th source fell below the noise on 2 of 2 sets for both methods; r restricted to 6-7.
   Impulsive tails nu in [6, 8] (finite fourth moment, infinite eighth); blur <= 0.2; gamma shape 1-2.5.
5. *Second-stage design* (lines orthogonal to every four estimated columns) and per-point noise weights: worst
   reference angle on 8 sets 6.90 -> 2.65 deg; comparator's algebraic extraction made robust (40 pencils, keep the
   most rank-one): one catastrophic 81 deg failure removed.
6. *Final datasets, first version (sd 0.8-1.25, noise eigenvalues 0.03-0.3):* the reference counted 6 of 7 sources on
   hidden_5 and dataset_3, the comparator on dataset_3. Diagnosis: the missed source was zero-kurtosis ternary each
   time; on dataset_3 at sd 0.80 next to three BPSK sources its rank ratio was 0.95 (invisible), on hidden_5 1.95
   (threshold 2.0). Both correct methods missing a source means weak identifiability of the DATA, so the data were
   changed, not the tolerance (CLAUDE.md): sd 1.0-1.25, noise eigenvalues 0.02-0.15, blur <= 0.15, and the reference
   got a third probing round. The moment-method controls failed every dataset in both versions (counts off by 1-3).
7. *Identifiability floor check* (`solution/evidence/stress_check.py`, justified by item 6; the evidence-budget
   default skips replicates): eight extra sets at the edge of the stated class (r = 7, zero-kurtosis sources at the
   smallest stated sd and largest blur, up to four BPSK sources, largest noise), both correct methods. **First
   result (ternary zero-kurtosis law): FAILED** — the reference missed a source on 5 of 8 sets, the comparator on 5
   of 8 (rank ratios of the missed ternary 1.37-1.55 against the threshold 2.0). Cause: a symmetric light-tailed law
   with fourth cumulant 0 departs from the Gaussian characteristic function only like t^6, too little at the
   arguments a 7-source mixture leaves usable. Since the stated class contains such members, the class itself was
   weakly identified at n = 400,000 (a reviewer's identifiability attack would have found it).
8. *Fix (same day):* the ternary law was replaced by `zkmix`, a symmetric mixture w x (two-point law at +-c) +
   (1-w) x (tau t_nu), w in [0.4, 0.6], nu in [4.5, 5.5], with (c, tau) solved for variance 1 and fourth cumulant
   EXACTLY 0. Third cumulant 0 by symmetry, sixth moment infinite (no cumulant of order 3-6 exists or is nonzero),
   characteristic-function deviation of order |t|^nu instead of t^6 (about 5x the ternary's at t = 1, 2x at t = 1.5).
   With an infinite eighth moment its SAMPLE kurtosis is biased negative (-0.03 to -0.74 at n = 2,000,000), so a
   moment method reads an erratic sub-Gaussian value instead of the true 0. All datasets regenerated; reference,
   comparator, moment controls and the stress check re-run.
9. *Second stress result (zkmix, r = 7): 6 of 8 corners exact for both methods; configs with three zkmix, or two zkmix
   next to a blurred PAM4, lost a source in both methods.* The limit is 7 sources on 5 sensors, not the family: the
   missing direction of the three-zkmix corner sat at noise level (ratio 0.77), so more data would not have fixed it.
10. *A second gap in the stated restriction:* a Kolmogorov floor admits a Gaussian rounded to a lattice of spacing 1
   (KS about 0.2), whose characteristic function equals the Gaussian one to 1e-5 on |t| <= 1.5 (computed): its
   direction cannot be recovered from a mixture whatever the method. The restriction now stated is a floor on the
   characteristic-function deviation on the band where a mixture is observable:
   max_{|theta| <= 1.5/sigma} |E e^{i theta s} - exp(-sigma^2 theta^2 / 2)| >= 0.06. It also excludes the tiny-atom and
   far-atom attacks (their deviation is at most their mass). Generated families on that band (exact characteristic
   functions, worst parameters): zkmix (w >= 0.5) >= 0.12, uniform 0.126, pam4 0.139, laplace 0.146, every other
   family >= 0.17; zkmix with w = 0.4 was 0.091, so w was restricted to [0.5, 0.6].
11. *Final class (2026-10-26):* r in {5, 6} (5 = d is kept so the count stays unknown and the method must not assume
   overcompleteness; 4 of 6 hidden sets have r = 6 > d), sd 1.0-1.25, noise eigenvalues 0.02-0.15, blur <= 0.15,
   zkmix w in [0.5, 0.6], nu in [4.5, 5.5]. Corner check (10 configs: up to three zkmix at sd 1.0 and blur 0.15, up to
   four BPSK, noise 0.09-0.15, r = 6 and 5): **exact count for both correct methods on 10 of 10**, worst line angle
   1.60 deg (reference) / 1.71 deg (comparator), weakest source's rank ratio >= 4.32 against the threshold 2.0, noise
   ratios <= 1.22 (`solution/evidence/stress_check.jsonl`).
12. *Final records (2026-10-26; `solution/evidence/`):* reference and comparator exact count on 9 of 9 datasets, worst
   line angle 0.92 / 0.81 deg (`calibration_table.txt`); `cumulant4`, `cumulant34` fail 6 of 6 hidden sets (count, or
   65-79 deg); `chf_origin_90` fails the two zkmix sets (count), `chf_origin_75` fails hidden_2 (6.52 deg);
   `single_stage` and `fixed_threshold` pass 6 of 6, so neither the second stage nor the calibrated rank test is claimed
   as a crux (shipped as positive variants). Tolerance `TOL_ANGLE_DEG = 2.5` = smallest 0.5-degree step >= 1.25 x
   max(0.92, 0.81, 1.60, 1.71) (nine datasets and the ten edge sets) = 2.13 -> 2.5. Verifier image: the generator
   reproduces every file byte for byte (`image_checks.txt`); exit-path isolation ALL PASS (`isolation_check.txt`);
   28 controls graded (oracle live: reward 1, 0 of 21 failed, 2335 s for probes + six runs on a loaded laptop; all 28
   as expected, `control_results.json`). `facts.txt`: smallest characteristic-function deviation 0.118 (floor 0.06),
   smallest angle 25.86 deg. `make_upload.py --check 392739`: OK; zip built (48 files, 66.9 MB).

## 7. Requirement -> verifier map (REVIEW_CHECKS C2.3; `tests/test_state.py` line numbers of 2026-10-26)

| Instruction requirement | Enforced by |
|---|---|
| exactly two keys, `num_sources` integer = r, `mixing_columns` exactly r arrays of 5 numbers, norm in [0.999, 1.001] | `_contract` (l. 666-694: keys, integer not bool/Decimal, R_MIN..R_MAX, shapes, numbers only, finite, NORM_LO/HI); duplicate keys rejected by `_no_duplicate_keys`; `test_output_contract`, `test_num_sources` |
| one-to-one matching with every line angle <= 2.5 deg | `test_mixing_columns` (`_matching_within`, TOL_ANGLE_DEG = 2.5) |
| six additional datasets, 400,000 snapshots each | `DATASETS` from `tests/data/ground_truth.json`; `_run` hands each `hidden_snapshots.npy` over as `snapshots.npy` |
| each run within 1800 s | `_run`: `proc.wait(timeout=CALL_TIMEOUT_SEC)`, process group killed (`_stop`) |
| 2 CPUs, 4096 MB, 10240 MB | `[verifier.environment]` of `task.toml` (container limits) |
| no network; `socket()` EACCES except AF_UNIX/AF_NETLINK; `io_uring_setup()` and 32-bit calls refused | `_disable_network` seccomp filter on every launch (`preexec_fn`); `test_graded_offline` (NET_PROBE, exit 0 only) |
| unprivileged user | `user=RUNNER` (uid 59999, `tests/Dockerfile`) |
| empty working directory and Numba cache | fresh `mkdtemp` work dir; data in a separate root-owned dir; `NUMBA_CACHE_DIR` inside the work dir; control `empty_workdir` |
| processes stopped and every created file deleted after each run | `_stop` (killpg + `_kill_runner_processes`), `_purge_runner_state` in the outer `finally` (files anywhere, SysV IPC); controls `state_carry`, `lingering_process`; `isolation_check.py` |
| exit status 0 | `_run`: output ignored unless `proc.returncode == 0`; control `crash_after_output` |
| `/root/mixing/` and `--data-dir` read-only | `_expose_estimator` (0755/0644, root-owned), data dir 0555 / files 0444 |
| only the standard library + numpy, scipy, pandas, numba | `ALLOWLIST_GUARD` (sitecustomize) on every launch; `test_package_allowlist`; controls `unlisted_package`, `direct_dependency` |

## 8. AI-assistance disclosure and author actions

- instruction.md, README.md and all code were drafted by Claude at the author's request (task built end to end).
  CLAUDE.md says the author writes instruction.md: the author should review or rewrite it and must disclose the AI
  assistance on the submission form.
- No blind or model trials were run (author's standing decision); pass5 robustness is unproven.
- After uploading: `python tools/make_upload.py --mark-uploaded 392739`.
