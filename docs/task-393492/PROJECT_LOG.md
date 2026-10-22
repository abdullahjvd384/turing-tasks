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
