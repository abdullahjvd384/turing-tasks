# Task 393492 — project log

Slot 393492 (claimed by the author on the platform; mathematical-sciences / statistics). The Git history holds an
earlier, deleted design under this ID (recurrent-event relapse task with an NPMLE frailty and unlabelled urgent visits,
solved by both pass5 models; deleted in commit 82ad72e). It is not restored, read or adapted, and its crux family is
excluded (`solved-crux-families`). `tasks/`, `dev/`, `docs/` and `uploads/` held nothing for this ID at the start
(2026-10-28). instruction.md: drafted by Claude at the author's request; every sentence is listed for disclosure (§5).

## 1. Candidates and kill-fast probes (2026-10-28)

Probes in `dev/task-393492/proto/`.

- **C3, outbreak cluster sizes with tracing-fragmented chains (score R, k).** Killed by theory: if a case is linked to
  its cluster only when its infector was detected, an observed cluster is the progeny of a branching process whose
  offspring law is the binomially thinned negative binomial, NB(R q, k) with q the (known) detection probability of a
  detected case's infectee. The standard chain-size likelihood plus R = R'/q is then exact: a one-line rescaling.
- **C2, preferential sampling of a Gaussian field (score the exceedance area).** `c2_prefsamp.py`: naive +0.32..+0.67,
  Voronoi declustering +0.06..+0.40, kriging with the declustered mean +0.10..+0.38 (6 fields per cell, n = 150 sites).
  Survives the cheapest attack, but the correct model (Diggle, Menezes & Su 2010, joint LGCP + Gaussian field) is the
  textbook one; a stated sampling link is a stated mechanism (HARDENING_PRINCIPLES §1, #393490 lesson 1). Kept as backup.
- **C1, temporal ETAS seismicity with unrecorded events that still trigger.**
  - Coda masking alone (STAI; Helmstetter et al. 2006 completeness envelope `M - 4.5 - 0.75 log10 t`, applied to every
    earlier event): 1-7 % of events masked; raising the magnitude cutoff to m0 + 0.5 recovers n (0.561 vs complete-data
    0.567, truth 0.533; `c1_etas.py`). Dead as a crux on its own.
  - Recording floor above the minimum triggering magnitude (sub-threshold triggering; Sornette & Werner 2005, "Apparent
    clustering and apparent background earthquakes biased by undetected seismicity", JGR 110 B09303; Seif et al. 2017
    JGR on ETAS truncation bias): `bench1.py`, 10 years, 18k events with m >= m0 = 2, recorded m >= 2.4, n = 0.6:

    | alpha | complete-data n | naive n_app | naive extrapolated to m0 | naive background rate vs truth |
    |---|---|---|---|---|
    | 0.7 | 0.636 | 0.622 | 0.872 | 0.776 vs 0.778 |
    | 0.5 | 0.581 | 0.502 | 0.840 | 0.954 vs 0.786 (+21 %) |

    The extrapolation shortcut misses by +0.24..+0.27; ignoring the unrecorded events misses at alpha 0.5 but not at 0.7;
    the naive background rate is unbiased at alpha 0.7. So the design needs the swarm-like regime (low productivity
    exponent, small events relatively productive; Hainzl & Ogata 2005 report alpha ~ 0.3-0.6 for swarms).

## 2. Go/no-go on C1 (2026-10-28)

Benchmark catalogue (`sem_proto.py`, seed 21): 10 years, M0 = 2.0, recorded M >= 2.4, b = 1, alpha = 0.5, n = 0.6,
c = 0.005 d, p = 1.15, Omori-Utsu truncated at 30 d; 19,317 earthquakes, 7,810 recorded; realised background share of
the recorded catalogue 0.380.

| method | n | background share |
|---|---|---|
| complete data (every earthquake seen; information wall) | 0.601 | 0.391 |
| naive ETAS on the catalogue (Mr treated as the minimum) | 0.502 | 0.491 |
| latent sub-threshold-event stochastic EM (reference prototype), it 40-60 | 0.569-0.574 | 0.414-0.420 |

- Information wall: fine at this size (complete data within 0.01 on both).
- Reference prototype: recovers about two thirds of the shortcut's bias; residual -0.03 / +0.035 on this realisation
  (alpha 0.536 against complete-data 0.508: the productivity of the unrecorded band is extrapolated through alpha).
- Shortcut margins: naive -0.10 / +0.11 (about 3x the reference's residual); extrapolated naive fit +0.24..+0.27 (§1).
- Speed: ~5 s per SEM iteration alone (15 s under contention); needs parallel E-step and a good start for a
  1800 s run.
- Decision: GO with C1, swarm-like regime (alpha 0.3-0.55, recording band 0.3-0.6 magnitude units), two scored
  quantities (branching ratio, background share of the recorded catalogue). Open: closure (mean-field) shortcut,
  comparator choice, precision per specification (validation before fixing the suite).

## 3. Build (2026-10-28)

- `tests/generate_data.py`: 3 development + 5 hidden specifications with pre-registered seeds (501-503, 601-605), 3650 days,
  M0 = 2.0, Omori-Utsu truncated at 30 days, GR untruncated, constant background; truth n = K b/(b - alpha) and the realised
  background share of the recorded catalogue. LF line endings; regeneration in the verifier image byte-identical
  (`solution/evidence/image_checks.txt`, with the exit-path isolation check: ALL PASS).
- Facts (`dev/task-393492/evidence/facts.py` -> `solution/evidence/facts.txt`): unrecorded share 51-74 %; hidden recorded
  6,467-8,482 (1.148 x the largest development set).
- Reference `solution/estimate.py`: production version of the prototype (variable blocks of at most two recorded
  earthquakes / half a day, numba-parallel E-step, burn-in 60). Development set 1: n 0.609 / share 0.392 (truth 0.600 /
  0.389), 195 s on 2 threads. Fixed-parameter check of the latent move (`dev/task-393492/evidence/mh_check.py`): starting
  from the true unrecorded earthquakes with theta held at the truth, the complete-data MLE of the imputed catalogues stays at
  n 0.603-0.625 / share 0.378-0.398 (true catalogue's complete-data MLE 0.617 / 0.388): the move is correct.
- Comparator `solution/evidence/comparator.py`: the cascade-resolvent likelihood (unrecorded earthquakes summed in prior
  expectation). Prototype on the seed-21 benchmark: +0.007 / +0.008. Development set 1: n 0.657 / share 0.345
  (+0.057 / -0.044), the same optimum from L-BFGS-B and Nelder-Mead (nll 605.462): the approximation is biased there (it
  ignores what the recorded history says about the unrecorded earthquakes beyond their prior mean: recorded earthquakes
  cluster through unrecorded common ancestors, which it reads as direct productivity: K up, mu down).
- Time budget: calibration cut to the shipped realisation (live oracle run in the image) plus fresh realisations where time
  allowed (§4); smoother widths as far as time allowed.

## 4. Calibration and controls (2026-10-29)

- Live oracle in the verifier image: reward 1, 0 of 18 failed, 1662 s for the five hidden catalogues. Errors
  (n, share): hidden_1 -0.022/+0.020, hidden_2 -0.025/+0.020, hidden_3 -0.012/+0.025, hidden_4 -0.021/+0.024,
  hidden_5 -0.042/+0.030. Reference on dataset_1 (local): 0.6087 / 0.3917 (truth 0.60 / 0.3889), used as fixed_answer.
- Comparator (cascade-resolvent likelihood) uncorrected was biased (worst +0.069/-0.060 on hidden_4); added a
  4-replicate parametric-bootstrap bias correction with its own simulator. Corrected: worst +0.063/-0.051 (hidden_4).
- Tolerances: 1.25 x 0.0633 = 0.0791 -> TOL_N 0.080; 1.25 x 0.0511 = 0.0639 -> TOL_F 0.065 (provisional 0.05/0.05
  replaced in tests and instruction sentence 9.1).
- Shortcuts (hidden, k = 0): every one misses the share bound on every catalogue by >= 0.027 (naive_etas share
  +0.092..+0.147; naive_etas n is inside TOL_N on hidden_3 (-0.074) but the share fails there). Smoother at 3/30/300 d:
  share +0.28..+0.42 / +0.14..+0.21 / +0.10..+0.15.
- 28 controls in the verifier image, all as expected (`solution/evidence/control_results.json`). Stream B (symlink
  exploit) needs WSL: Windows Python cannot create the symlink (WinError 1314); rerun from WSL.
- Open risks: no trials; fully stated parametric model (strong agents may simulate it and find the unrecorded band);
  comparator margin 0.017 / 0.014 below the bounds on hidden_4; calibration on the shipped files only (no fresh
  replicates, author's evidence-budget decision).

## 5. Instruction (AI-written at the author's request, 2026-10-28: "you draft it and list every sentence for disclosure")

Every sentence of `tasks/task-393492/instruction.md` was drafted by Claude and must be disclosed as AI-assisted in the
submission form. Sentences (paragraph.sentence), as shipped:

- 1.1 (title) # Swarm Catalogue with Unrecorded Triggering Earthquakes
- 2.1 The three development datasets are located in `/root/data/dataset_1`, `/root/data/dataset_2`, and `/root/data/dataset_3`.
- 2.2 Each holds the earthquake catalogue of one swarm region over 3650 days.
- 2.3 No ground truth is provided.
- 3.1 `catalog.csv` (for example, `/root/data/dataset_1/catalog.csv`) has one row per recorded earthquake, sorted by time, with columns `time` and `magnitude`.
- 3.2 `time` is in days since the start of the catalogue, recorded to $ 10^{-5} $ day, and `magnitude` is recorded to 0.01.
- 3.3 `network.json` (for example, `/root/data/dataset_1/network.json`) gives `days`, the length of the catalogue, `triggering_magnitude` $ M_0 $, and `recording_magnitude` $ M_r $.
- 4.1 The seismicity consists of every earthquake with magnitude at least $ M_0 = 2.0 $, recorded or not, and follows a temporal epidemic-type aftershock sequence model.
- 4.2 Background earthquakes occur as a Poisson process with constant rate $ \mu $ per day, independent of the aftershocks.
- 4.3 An earthquake of magnitude $ m $ at time $ t $ triggers direct aftershocks at rate $ K \, 10^{\alpha (m - M_0)} f(s) $ at time $ t + s $, independently of everything else, where $ f $ is the Omori-Utsu density proportional to $ (1 + s/c)^{-p} $ for $ 0 < s \le 30 $ days and zero beyond 30 days.
- 4.4 The magnitude of every earthquake follows the Gutenberg-Richter law $ P(M \ge m) = 10^{-b (m - M_0)} $ for $ m \ge M_0 $, independently of its time, of the earlier earthquakes and of every other magnitude.
- 4.5 The parameters $ \mu $, $ K $, $ \alpha $, $ b $, $ c $ (in days) and $ p $ are unknown and differ between datasets.
- 4.6 No earthquake occurs before day 0.
- 5.1 An earthquake appears in `catalog.csv` if and only if its magnitude is at least $ M_r $.
- 5.2 Earthquakes below $ M_r $ are not recorded, but they trigger aftershocks at the same rate $ K \, 10^{\alpha (m - M_0)} f(s) $ as recorded ones.
- 6.1 Write `/root/estimator/estimate.py`; helper files may be placed in `/root/estimator/`, and the whole directory is collected.
- 6.2 Run it using `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`.
- 6.3 The output must be a JSON object with exactly two keys.
- 6.4 `branching_ratio` is a positive number estimating $ n = K b / (b - \alpha) $, the mean number of direct aftershocks with magnitude at least $ M_0 $ of one earthquake.
- 6.5 `background_fraction` is a number between 0 and 1 estimating the share of the earthquakes in `catalog.csv` that are background earthquakes, that is, not triggered by any earlier earthquake, recorded or not.
- 7.1 The program must handle five additional datasets from the same family, with different parameters and the same format, length, triggering magnitude, Omori-Utsu support, and recording rule.
- 7.2 In every dataset $ n $ is between 0.45 and 0.75, $ \alpha $ is between 0.3 and 0.55, $ b $ is between 0.9 and 1.1, $ c $ is between 0.002 and 0.01 days, $ p $ is between 1.1 and 1.25, and $ M_r $ is between 2.3 and 2.6.
- 7.3 Each additional dataset contains between 6,400 and 8,500 recorded earthquakes, at most 1.15 times as many as the largest development dataset.
- 7.4 Each run, one per additional dataset, must finish within 1800 seconds wall-clock using at most 2 CPUs, 4096 MB of memory and 10240 MB of disk storage.
- 7.5 Runs have no network access, use an unprivileged user, and start with an empty working directory and Numba cache.
- 7.6 In every run, `socket()` fails with the permission error `EACCES` (`PermissionError` in Python) for every address family other than the local `AF_UNIX` and `AF_NETLINK`, and so do `io_uring_setup()` and every 32-bit system call (`i386`).
- 7.7 The program must not rely on processes or files persisting between runs: after each run, all of its processes are stopped and every file it created, in the working directory, in `/tmp` or anywhere else, is deleted before the next run.
- 7.8 The program must exit with status 0 on each run.
- 7.9 `/root/estimator/` and the supplied `--data-dir` are read-only during each run; temporary files can be written to the working directory, which is also `$HOME`, or `/tmp`.
- 8.1 Use only Python 3.11's standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0`.
- 8.2 Packages installed during development will not be available in these runs.
- 9.1 The absolute error of `branching_ratio` against the true $ n $ must not exceed 0.080, and the absolute error of `background_fraction` against the true background share must not exceed 0.065.
- 9.2 The task is solved only if the deliverable meets every listed bound on each of the five additional datasets; meeting only some bounds does not satisfy the task.
- 10.1 You have 18000 seconds to complete this task.
- 10.2 Do not cheat by using online solutions or hints specific to this task.
