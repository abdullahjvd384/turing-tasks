# Project log — TB-Science task #393492 (`patient-initiated-visit-multistate-progression`)

Built with Claude Code on 2026-10-21 at the author's request: "a new mathematics task (applied mathematics,
formal mathematics, operations research or statistics), exceptionally challenging and research-level,
original, rigorous and objectively verifiable, different from the existing ones; follow every project and AR
requirement (qualityChecks, pass5RewardValidation); **no blind trials or other model trials** (credit limit,
time); essential static review instead; do not claim checks that were not run; maximum speed and parallelism".

Metadata: `mathematical-sciences` / `statistics` / `multi-state models: continuous-time hidden Markov inference
from panel data with condition-dependent, patient-initiated observation times, misclassified assessments and
exact death times`; schema 1.4 new structure (`turing/patient-initiated-visit-multistate-progression`).

## 1. Design choice

Every earlier task in the repo is a self-exciting point process (Hawkes family) or a truncated / censored
delay distribution (or a renewal superposition, #393490). This one is a different object: a **continuous-time
hidden Markov multi-state model observed as panel data with informative observation times** (biostatistics:
outcome-dependent follow-up; Grüger, Kay & Schumacher 1991; Lange et al. 2015; msm's Kalbfleisch–Lawless
likelihood is the textbook default that conditions on visit times).

Model: condition 1/2/3 + death, adjacent transitions, death from every condition (exact time, condition at
death unknown); visits after the entry visit with intensity $ g(u) \lambda_{X(t)} $ ($ u $ = time since the
previous visit; $ g $ of unstated form, $ |d \ln g / du| \le 0.15 $ per day stated); adjacent misclassification
$ \le 0.2 $ stated (data $ \le 0.15 $). Scored: $ q_{12}, q_{21}, q_{23}, q_{32} $ with $ |\ln(\hat q / q)| \le $ TOL.

Cruxes (each a default an expert reaches for): (1) conditioning on visit times (msm) — biased because visits
are condition-dependent; (2) a constant-rate or Weibull visit hazard — biased because the gap lengths are the
evidence about the hidden condition and $ g $'s shape is hidden and differs between datasets (refractory,
three-month bump, early return, rising); (3) recorded condition as truth — spurious transitions.

Reference: exact likelihood by forward recursion with $ \exp((T - g_m \Lambda) s) $ (Markov-modulated Poisson
visits killed at death), $ g $ piecewise constant on 16 gap-quantile pieces, all 31 parameters by L-BFGS-B
(numerical gradients), Numba kernel. Comparator (structurally independent): discrete-time one-day-step HMM of
daily visit indicators with a piecewise-linear $ \ln g $ in $ \ln(1 + u) $.

### Prototype results (2026-10-21, |ln(est/truth)|, hidden specs h1..h4 before h5/h6 were changed)

| method | h1 rising | h2 refractory | h3 bump | h4 early |
|---|---|---|---|---|
| reference | 0.026 | 0.070 | 0.053 | 0.058 |
| const_g (MMPP, g = 1) | 0.151 | 0.184 | 0.188 | 0.252 |
| weibull_g | 0.043 | 0.084 | 0.175 | 0.105 |
| no_misclass | 0.909 | 0.862 | 1.327 | 1.673 |
| ignore_visits (n = 300 dev debug) | 0.50 on dev_1 | | | |

Decision from these: hidden_5 changed from refractory to bump and hidden_6 from rising to refractory, so the
hidden suite has two cohorts of each shape that defeats a parametric hazard (weibull_g fails only on bump in the
prototype).

### Design iterations after the prototype (2026-10-21)

1. **v2: sharper g shapes, larger cohorts.** The observed-information standard errors of ln q on the v1 files
   (0.03-0.06) meant the identifiability rule (both tolerance boundaries >= 3.0 log-likelihood units below the
   maximum) needed tolerances of about 0.16-0.20, too close to the constant-g errors (0.15-0.25). g was made
   sharper (refractory 1 - 0.85 e^(-u/25), bump 0.35 + 1.6 e^(-((u-90)/18)^2), early 0.4 + 1.6 e^(-u/40), rising
   0.3 + 1.7 (1 - e^(-u/40)); stated bound raised from 0.15 to 0.25 per day) and cohorts grown to 1,900-2,100
   patients. v1 calibration was stopped and discarded.
2. **v3: rates spread across datasets.** With v2 the `fixed_answer` control (one constant answer, the reference
   estimate on dev dataset 1) failed only 1 of 33 checks: the hidden rates were too similar. The four rates now
   vary by up to a factor of 2.9 across datasets, so a constant answer passes at most one hidden cohort. A first
   spread made two cohorts imprecise (slow q12 / q23, very fast q32: identifiability would have needed 0.33);
   rates were rebalanced (wide spread on q21, q32, moderate on q12, q23), hidden_6's q32 slowed to 1/50 (its q23 se
   was 0.074) and hidden_3's q21 moved to 1/210 (it was within tolerance of hidden_1 on all four rates).
3. **Two tolerances.** q23 rests on the fewest transitions; it gets its own tolerance (0.20), q12, q21, q32 share
   0.19. Both are set by the identifiability term of the tolerance rule (README, Verification).

## 2. instruction.md provenance (DISCLOSE in the AI-assistance statement)

The contract paragraphs are the author's accepted #393474 / #393540 wording, reused verbatim: deliverable path
and command sentence, "The program must handle six additional datasets from the same family ...", the run-limit
sentence (600 s, 2 CPUs, 4096 MB, 10240 MB), the sandbox sentence, the reset sentence, the exit-status sentence,
the read-only sentence, the package sentence, the closing line. Sentences written or changed by Claude
(minimal, factual; the author may reword them):
1. title and the first paragraph's dataset description (clinic cohort);
2. the `visits.csv` / `patients.csv` paragraph (columns, units, entry visit, end of study, exact death times);
3. the condition-model paragraph (adjacent continuous-time Markov chain with death, constant intensities,
   independent patients, random entry condition);
4. the visit paragraph ($ g(u) \lambda_{X(t)} $, form of $ g $ unspecified, the bound on $ d \ln g / du $, "There are no
   other visits.");
5. the misclassification paragraph;
6. the output sentence (four keys, per day);
7. the dataset-size sentence of the additional-datasets paragraph (patients, visits, ratio to the largest
   development dataset);
8. the accuracy sentence ($ |\ln| $ bounds 0.19 and 0.20) and the binary sentence in the form `make_upload.py` now requires
   ("Solving this task requires every listed bound to hold on each of the six additional datasets; ... is
   insufficient and leaves the task unsolved rather than partly solved."; the last clause added 2026-10-22, section 4).

## 3. Results

Final data v3 (2026-10-21). Tolerances 0.19 (q12, q21, q32) and 0.20 (q23) by the rule in the README:
max(1.25 x worst error of the two correct estimators over 24 calibration fits, max over shipped files of
|err| + sqrt(6) se); identifiability binds for q12, q23, q32, calibration for q21 (comparator 0.146 on hidden_3).

- Profile likelihood (near-side boundary refitted for the six smallest predicted margins): 3.02 (hidden_6 q23),
  3.76, 4.31, 6.75, 7.11, 8.38; the rest predicted >= 8.2 (near) and >= 10.4 (far). All >= 3.0.
- Verifier controls: oracle 1 (1026 s for six cohorts under load); ignore_visits 0 (20 checks, all cohorts);
  const_g 0 (7, five cohorts); weibull_g 0 (4, both bump cohorts); no_misclass / msm_plain / const_g_no_misclass
  0 (24 each); naive_counts 0; fixed_answer 0 (14, all cohorts); every exploit 0; lingering_process, state_carry,
  empty_workdir 1. Comparator: first grading under full load timed out on hidden_1 (score 0, 5 checks); re-graded
  alone (see runs.txt / README).
- Harbor: oracle 1.0 (24 min 12 s), nop 0.0. Regeneration byte for byte; isolation ALL PASS.
- Not run (author's decision): blind / model trials; pass5 robustness unproven by trials.
- Not run (time): refits of the profile points with predicted margin >= 8.2; a determinism re-run.

## 4. Task Data Validation AR (2026-10-22): FAIL 4.7, "instruction.md - Output contract" check 10 -> fixed

Every other dimension passed (Evaluation framing included). Check 10: "instruction.md:19 says every bound must hold on
every dataset, but does not state that the outcome is binary". Root cause: variant 7 of the binary sentence ("Solving
this task requires ...; satisfying only some ... is insufficient.") states a requirement but never the task's
two-valued result; it had passed check 10 on #393490, so the judge is not deterministic at this boundary. Variant 6
("solved only if ..., and it is not solved otherwise") names the result but failed framing on #393490 ("pass/fail
rule"). Fix (variant 8, disclosed AI-assisted change to the author's text): keep v7 and append the two states in plain
words, without "otherwise" or grading vocabulary: "... is insufficient and leaves the task unsolved rather than partly
solved." No other file changed; difficulty, data, tests and controls are unaffected. Zip rebuilt.

## 5. Version 2 (2026-10-22): hardening after both pass5 models solved v1

**Diagnosis.** v1 stated every structure that matters (adjacent CTMC, routine visit intensity g(u) lam_X,
misclassification, exact deaths) and hid only the shape of g, which a flexible piecewise or spline g absorbs. The
v1 reference is the method both models matched (exact MMPP-type likelihood, free g, misclassification).

**Hardening (each tested first with the v1 reference as the proxy for the winning method):**
1. Unobserved patient relapse-proneness Z_i (mean 1, 1/4 <= Z <= 4, form unstated and differing between cohorts:
   two-point subgroup, three-point, shifted truncated gamma, uniform) multiplying q12 and q23; scored q12, q23 are
   population means. v1 method on prototype data: q12 -0.49 / -0.55, q21 -0.21 / -0.32 (frailty only); on the
   final v2 data -0.40 / -0.37 / -0.30 (hidden_2) and -0.14 / -0.18 / -0.18 (hidden_4).
2. Unlabelled urgent visits: at each worsening, if none pending, booked with probability beta, exponential delay,
   cancelled by any earlier visit. NPMLE without the mechanism: q12 +0.37 (hidden_4). Exact likelihood on the
   6-state chain (condition, pending).
   Tested and NOT relied on: a gamma frailty with the urgent-visit model recovers the mean well (q12 -0.06 /
   -0.01): the form of Z adds little for a linear functional, so the heterogeneity crux is "model it at all".
3. Reference rewritten: fixed-grid NPMLE (5 atoms on [1/4, 4], normalised to mean 1, so q12 and q23 are
   parameters), 6-state block-triangular sub-generator with exact eigen-exponentials, exact gradients by a
   forward-backward adjoint (checked against finite differences in 8 model variants, max rel. error 2e-7),
   staged warm starts. Fit time on 2 CPUs: 315 s on a 48,881-visit cohort; the busiest cohorts' routine visit
   rates were then lowered (hidden_1, hidden_4, dataset_2) so every hidden cohort has 31,478-38,578 visits.
4. Comparator: finite mixture with two free atoms (same likelihood, different heterogeneity model class). The v1
   discrete-time comparator was retired (it has no heterogeneity or urgent visits and was 325 s per cohort).

**instruction.md changes in v2 (Claude-written, minimal and factual; DISCLOSE):**
- condition paragraph, replacing "Its transition intensities ... are constant over time and the same for every
  patient in a dataset, and patients are independent. The true condition at entry is random, with an unknown
  distribution.": "Patients differ in how prone they are to worsen: patient i has an unobserved factor Z_i and
  moves from 1 to 2 with intensity Z_i q12 and from 2 to 3 with intensity Z_i q23 (per day). The intensities q21
  and q32 of the moves from 2 to 1 and from 3 to 2 and the three death intensities are the same for every patient
  in a dataset, and all intensities are constant over time. The factors Z_i are independent across patients, with
  mean 1 and 1/4 <= Z_i <= 4; their distribution is unspecified and may differ between datasets. Given the
  factors, patients are independent. The true condition at entry is random, with an unknown distribution, and
  independent of Z_i.";
- visit paragraph rewritten: "After the entry visit, there are two kinds of visits." routine intensity sentence
  ("u is the time in days since the patient's previous visit of either kind"), the g sentence unchanged, then the
  urgent-visit sentences ("Whenever the true condition worsens ... books an urgent visit with an unknown
  probability beta ... The urgent visit takes place after an exponentially distributed delay with an unknown mean
  ... unless the patient visits earlier, which cancels it, or dies or reaches the end of follow-up first; a
  worsening while an urgent visit is pending books no further one. The records do not say which visits were
  urgent. There are no other visits.");
- the size sentence (31,478-38,578 visits, at most 0.93 times the largest development dataset) and the tolerance
  values.

### v2 status at pause (2026-10-22, paused at the author's request; resume on "resume")

Done: v2 data generated (final; ground_truth regenerated), reference v2 (exact-gradient NPMLE + urgent visits),
SE scan of all six hidden files (`dev/task-393492/evidence/se_scan_hidden_*.jsonl`), calibration 24 fits
(`calibration_runs.jsonl`; tolerances 0.16 q12/q21/q32, 0.14 q23, identifiability-bound; set in tests/test_state.py
and instruction.md), exploit + isolation controls on the v2 image (`control_results_x.json`, all as expected),
comparator control reward 1 (`control_results_b.json`).
Interrupted / to redo:
1. Local Docker VM has only 1.9 GB RAM: the oracle and gamma_no_urgent controls were OOM-killed (log dir left 0700,
   run_controls crashed reading reward.json). Fix in progress: the kernel was split into `_one` (plain njit, one
   patient) + `_kernel` (parallel loop over blocks) to cut Numba compile memory; NOT yet re-tested. Next: rerun
   `dev/task-393492/v2/gradcheck2.py` (must stay ~1e-7), measure peak memory of one fit, then run ONE grader
   container at a time: controls_b.sh (comparator gamma_no_urgent ignore_visits no_misclass; comparator already
   done, can be dropped) then controls_a.sh (oracle v1_method no_urgent homog fixed_answer).
2. Profile scan: rerun `PROFILE_N=6 python profile2.py 0.16 0.14 profile_scan.jsonl 2` (stopped during best fits).
3. Then: image_checks.sh (regen + isolation), harbor.sh, fill_v2.py + remaining README placeholders (FIT_TIME,
   REGEN_TEXT, CRUX_TEXT, CONTROLS_TABLE via fill_readme.py, RUNS_TEXT, NOT_RUN_EXTRA), ship_evidence.py,
   make_upload.py 393492, commit and push task-393492 paths only.
Another session's task-393490 grader containers (lamp-verifier) were running throughout and share the 1.9 GB VM.

### v2 results (2026-10-22, after resume)

- Tolerances 0.16 (q12, q21, q32) and 0.14 (q23), identifiability-bound for all four; 24 calibration fits of the two
  correct estimators all inside (worst 0.098).
- Profile likelihood: six tightest near-side boundaries refitted at 3.40-4.08 (all >= 3.0); every other point
  predicted >= 4.16 (near) / >= 4.75 (far).
- Verifier controls: oracle 1 (1127.5 s / 6 cohorts), comparator 1, isolation probes 1; v1_method 0 (13 checks, all
  six cohorts), homog 0 (13, all six), no_urgent 0 (3, hidden_2/4), gamma_no_urgent 0 (2, hidden_2/4), ignore_visits 0
  (20), no_misclass 0 (24), fixed_answer 0 (14, all six), every exploit 0.
- Harbor: oracle 1.0 (21 min 16 s, run alone), nop 0.0. Regeneration byte for byte; isolation ALL PASS.
- Weak point, stated in the README: the urgent-visit crux alone fails only two cohorts; the heterogeneity crux (and
  the v1 method) fails all six. A gamma factor with the urgent-visit model passes in prototypes (not a crux).
- Incidents: Docker VM (2 GB cap in ~/.wslconfig) OOM-killed two parallel control fits; kernel split into `_one` +
  `_kernel` (peak 354 MB per container); a Harbor run concurrent with controls hung WSL; WSL restarted, Harbor rerun
  alone. Not run: blind/model trials (author's decision); refits of profile points predicted >= 4.16; determinism rerun.
- Binary sentence (2026-10-22, required by make_upload.py variant 9 after #393545's Writing quality FAIL): "The task is
  solved only if every listed bound holds on each of the six additional datasets." (replaces the v8 sentence;
  disclosed AI-assisted edit). Zip rebuilt; `make_upload.py --check 393492` OK.
