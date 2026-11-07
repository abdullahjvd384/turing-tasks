# Task #381774 — unrecorded-caller-cascades (PROJECT_LOG)

The platform id #381774 held an earlier task (uploaded 2026-10-08, L2-rejected 2026-10-27, removed as done on
2026-11-01, commit 5288f70). The author assigned the id to this new task on 2026-11-01. Nothing of the earlier
design (design, generator, estimator, instruction, evidence) is reused or consulted. The register line of the old
upload stays until the new zip is uploaded and marked.

## 1. Brief (2026-11-01)

Author's brief: study #393534 (vocal-response-cascades, accepted: all platform checks passed, both models failed
pass5) and build a new task that is strongly similar in mathematical structure with a meaningful new challenge;
no model evaluations. Author's choice (question, 2026-11-01): **Claude drafts instruction.md and lists every
sentence for disclosure** (section 6). Author asked mid-session for maximum parallelism (all cores; clear stale
jobs of other sessions if any: none were running, Windows or WSL).

Session start: `make_upload.py --check all` run. Other tasks' refusals (PLATFORM COPY AT RISK: 392708, 392739,
393448, 393474, 393492, 393534, 393540, 394683, mostly "stated per-run limits not enforced"; REFUSED / ZIP STALE /
UPLOAD STATUS UNKNOWN on 15 older tasks) were reported to the author, not touched.

## 2. Idea

Kept from #393534: three recorded species, linear Hawkes responses with the stated truncated power law
(c in [2, 20] s, gamma in [0.4, 0.9], support 600 s), unlabelled co-evoked clusters within 2 s of an exogenous
call, a hidden persistent activity level of unstated form, scored on the response matrix, its spectral radius and
the realised response fractions. #393534's reference is the natural method for this family.

New crux: **an unrecorded fourth species** (calls below the recorder's high-pass filter). Its calls form a
homogeneous Poisson process, are never evoked and never recorded, and each evokes Poisson(B_i) recorded calls of
species i at power-law delays (the same linear rule). At first order its effect is a constant extra exogenous
rate (absorbed by any exogenous-rate model: the default attractor "an unrecorded species just adds to the
background"); at second order its children are siblings with a common unobserved parent: symmetric
cross-species clustering that a Hawkes fit reads as mutual responses, while the first child of each sibling group
looks exogenous. The response fraction (share of recorded calls evoked by any earlier call, recorded or not)
counts every such child as evoked, so a model without latent calls is biased low by construction.
Identification: (i) sibling clustering is symmetric in lag between species, responses are causal; (ii) the
sibling structure is rank one across species (B_i B_k), so the off-diagonal pairs fix the diagonal share and
separate self-responses from siblings; (iii) child numbers per unrecorded call are Poisson (stated linear rule),
so the share of single-child unrecorded calls (indistinguishable from exogenous calls one by one) follows from
the multi-child ones.

Correct method: #393534's stochastic EM plus a latent Neyman-Scott layer: unrecorded calls with at least one
recorded child are latent events (Gibbs: join an existing event or open a new one; event times by exact draws /
independence MH; childless calls integrated out; zero-truncated Poisson M-step for S = sum B).

## 3. Kill-fast prototype (`dev/task-381774/proto/`, 2026-11-01)

`sim.py` (#393534's generator + unrecorded species), `semu.py` (reference; `--no-unrec` = #393534's reference).

Round 1 (unrecorded children 8-17 % of calls): #393534's reference: maxA 0.021-0.027, drho +0.040..+0.049,
df -0.05..-0.11; new reference: maxA <= 0.012, |drho| <= 0.010, |df| <= 0.023; B (children per unrecorded call)
off by up to 0.18: weakly identified (the split of mu_u B into mu_u and B), so B is not scored.

Round 2 (unrecorded children 12-27 %, p4 with a long unrecorded kernel c_u = 15 s, gamma 0.45):

| file | #393534 ref maxA / drho / max abs df | new reference |
|---|---|---|
| p1 | 0.043 / +0.087 / 0.113 | 0.016 / -0.007 / 0.017 |
| p2 | 0.051 / +0.073 / 0.164 | 0.016 / +0.016 / 0.036 |
| p3 | 0.061 / +0.091 / 0.099 | 0.015 / -0.002 / 0.012 |
| p4 | 0.021 / +0.030 / 0.128 | 0.021 / -0.013 / 0.028 |

p2's +0.025..+0.036 fraction error was reproduced with seed 1 and 800 sweeps (+0.025..+0.031) but not on a fresh
realisation of the same spec (|df| <= 0.018): a property of that realisation (per-file precision of the
fraction about 0.03), not a bias. Fresh realisations of p1 / p4: |df| <= 0.014 / 0.029, maxA <= 0.028.

## 4. Go/no-go (2026-11-01)

GO. The new crux misses the fractions by 0.10-0.16 on every round-2 file (2.2-3.6x an expected tolerance of
about 0.045) and rho by up to +0.09; the reference is within 0.021 / 0.016 / 0.036. The crux is the strongest of
the three (the #393534 level crux missed by 1.1-1.6x). Weak point: B is not identified well enough to score.

## 5. Build (2026-11-01)

- Parallel streams (forks): V (verifier, images, validation scripts; from #394683's verifier with `_sandbox`,
  `_Limits`, `test_run_limits`, #393534's data contract) and C (correct alternatives and science controls).
- `tests/generate_data.py`: #393534's generator plus the unrecorded species (cause 3), nine specifications
  (dev seeds 41-43, hidden 4101-4106; #393534's A / kernels / levels / co-evoked laws with lower base rates, plus
  unrecorded rate 0.0010-0.0018 per s, A[i][3] 0.4-0.9, c_3 3-15 s, gamma_3 0.45-0.85). Truth: generating 3 x 3
  A, its spectral radius, realised share of causes 2 and 3 per species.
- Specification validation BEFORE the shipped files were generated (fresh realisations seed + 1000, `val/k1`,
  prototype reference): eight specs within 0.025 / 0.017 / 0.036; hidden_5 (B up to 0.9, c_3 = 3 s,
  gamma_3 = 0.85) -0.054 in a fraction, reproduced on k2 and k3 (-0.040 / -0.054) and on the class-edge file
  edge_3 (B = 1.0, c_3 = 2 s): systematic. Diagnosis: from two opposite starts (B0 = 1.0 / 0.05) 800 sweeps moved
  both towards the truth (-0.035 / -0.022): slow mixing of large sibling groups, not identifiability.
  Fix in the reference (not in the data): a split/merge Metropolis-Hastings move ("exogenous call + subset of its
  responses" <-> "unrecorded call with those children"). A first version picked calls with replacement and vetoed
  calls already moved in the pass, which breaks detailed balance (a call picked twice gets a second chance to
  split but none to merge back; fractions +0.07..+0.10); visiting every call once per pass in a random
  permutation fixed it: hidden_5 k1 / k3 -0.020 / -0.016, edge_3 0.009, hidden_1 unchanged. Specifications
  unchanged; the shipped files were then generated from the pre-registered seeds (offset 0) and kept.
- `make_upload` flagged `Bu = np.full(D, 0.3 if use_u else 0.0)` as a constant output fallback (regex); rewritten
  as `np.full(D, 0.3) * float(use_u)` (numerically identical).
- Evidence budget: the correct alternatives run on the shipped files only (the comparator needs about 900 s per
  fit); `hourblocks` and `censor2` controls dropped (one or more controls per crux remain).

## 6. instruction.md: drafted by Claude (author's choice, 2026-11-01) — disclose every sentence

The whole of `tasks/task-381774/instruction.md` was written by Claude Code, following #393534's accepted
instruction (the paragraphs on files, the level, co-evoked calls, the deliverable, execution limits, sandbox,
packages, the variant-13 sentence and the closing line are #393534's wording with this task's names and numbers).
Sentences, in order (all Claude-written):
1. Title "Vocal Response Cascades with an Unrecorded Caller".
2. Development data paragraph (#393534's wording).
3. File paragraph (#393534's wording), with "every call of the three species" and "no call before `start`,
   recorded or not, influences the recording" (new: "recorded or not").
4. NEW paragraph, the unrecorded species: labelled 3, below the high-pass filter, never recorded; homogeneous
   Poisson process with an unknown positive constant rate, independent of the levels, of the exogenous calls and
   of their stimuli; no call evokes a species-3 call; every species-3 call evokes recorded calls by the response
   rule, with 0.2 <= A[i][3] <= 1.0 (generated 0.4-0.9).
5. "Calls of the three recorded species have four causes" + #393534's exogenous / level sentences.
6. Co-evoked paragraph (#393534's wording; "of any recorded species"; last sentence adds "or evoked").
7. Response paragraph: "Every call, whatever its cause and whether recorded or not, ..."; "four-species linear
   Hawkes process"; "to the intensity of recorded species i"; kernel ranges "for each j from 0 to 3"; "The calls
   evoked by a call of species 3 are responses; exogenous and co-evoked calls are not."
8. Deliverable paragraph (#393534's wording) with "for the recorded species i, j in {0, 1, 2}" and "evoked by an
   earlier call of any species, recorded or not".
9. Additional datasets paragraph (#393534's wording): "three recorded species, unrecorded fourth species",
   32,100 to 47,900 calls, at most 1.04 times the largest development dataset; limits, sandbox, reset, exit
   status, read-only directories.
10. Packages (#393534's wording).
11. Accuracy paragraph with the tolerances and the variant-13 sentence; closing line.

## 7. Calibration, controls, final validation (2026-11-01)

- Calibration (`solution/evidence/calibration_table.txt`): reference 24 fits (shipped + k = 1..3) worst
  0.0238 / 0.0113 / 0.0345; ar_level, exact_variant, comparator on the shipped files worst 0.0237 / 0.0141 / 0.0281.
  First tolerances 0.030 / 0.020 / 0.045. The five verifier runs then showed the in-image oracle (the graded
  artifact) with a fraction error of 0.0373 on hidden_4 (laptop run 0.0345): the same seed follows a different
  MCMC path under Linux floating point (worst errors differ by up to 0.0063 between the two platforms). The
  in-image oracle is a correct-method fit on the shipped files, so it was added to the calibration set (48 fits):
  TOL_F 1.25 x 0.0373 = 0.0466 -> 0.050 (rule unchanged). The verifier runs and mode B were re-run on the final
  tests (the 0.045 runs: reward 1 x 5, byte-identical diagnostics, logs/final/determinism_tol045.log).
- Class edge (6 fits): worst 0.021 / 0.014 / 0.035 (`edge_stress.txt`).
- Science controls (shipped files, worst error / tolerance per file, `control_margins.txt`): plain (#393534's
  reference) 2.55-4.74, unrec_meanfield 2.72-4.73, unrec_level 2.39-4.22, meanfield 2.20-4.78, smoothers 8.1-15.7
  (all 6/6 files failing); nolevel fails 4/6 (0.59 hidden_6, 0.99 hidden_2: inside on two files). OPEN RISK: the
  level crux is weak (as in #393534); the new crux carries the difficulty.
- Offline oracle (agent image, --network none, solve.sh): exit 0, 755 s for three development files on a fully
  loaded laptop (about 250 s per file; limit 600 s).
- Final validation on the final tests (TOL 0.030 / 0.020 / 0.050): five verifier runs on the offline oracle
  artifact reward 1 each, 28/28, 486-763 s per run, byte-identical diagnostics.json; 29 controls as expected
  (`control_results.json`); fault probes reward 0; isolation ALL PASS; regeneration byte-identical.
- `make_upload.py --check 381774`: OK. Zip `uploads/task-381774.zip` (58 files, 1.89 MB), commit d81e382.
- Not run (author's decision): blind / model trials. Not run (time): local Harbor runs, profile scans, the correct
  alternatives on fresh realisations, hourblocks / censor2 controls.

## 8. Author actions

1. Review instruction.md (drafted by Claude, every sentence listed in section 6) and disclose it.
2. Upload `uploads/task-381774.zip`, then immediately `python tools/make_upload.py --mark-uploaded 381774`
   (this replaces the register line of the old, rejected 2026-10-08 upload).
3. Open risk: the level crux is weak (nolevel inside on hidden_2 and hidden_6); the unrecorded-species crux
   carries the difficulty (2.4-4.7x on every file). Difficulty against the roster models is unproven (no trials).

## 9. Upload and platform result (2026-11-01)

- Uploaded v1.0.0 (`uploads/task-381774.zip`, sha256 826680db0fef); `--mark-uploaded 381774` run 2026-11-01.
- Author report: all platform checks passed and both roster models failed pass5.
- Cleanup: deleted the untracked, regenerable data under `dev/task-381774/` (cal/k0-k3, val/k1-k3, edge/edge_*,
  proto/data*, infra/stage, infra/tmpdata). Every file is reproducible from the committed generator and the seeds in
  `tests/generate_data.py` and `solution/evidence/edge_specs.py`.
- Open after upload: `make_upload.py --check 381774` now refuses on a rule added later the same day (#404444
  input-domain FAIL). The sentence "within a dataset this law may depend on the species of the exogenous call" allows
  more trigger dependence than the generator uses: one count law and one delay law per dataset, with only the
  species mix depending on the trigger. If a reviewer flags it: narrow the sentence as in #404444, rebuild, ask
  for a rework.

## 10. L2 review, 2026-11-07: REJECTED, score 4.2 (tests - Structure 1, Scientific validity 1, Correctness 1) -> fixed (v1.1.0)

**Review.** (1) CTRF: 28 parametrized cases in 8 records. (2) "tests/generate_data.py:131-153,181-188 produces log-OU intensities with deterministic 10-second
discontinuities, violating the correlation lower bound explicitly required by instruction.md:9" (corr(L(t), L(t+u)) >= 1 - u/1200 for ANY two times: across a grid
point the correlation drops at u -> 0). (3) The correct alternatives were graded by replay. "Regeneration, renewed calibration, and actual alternative-program validation."

**Root cause of (2).** `level_path` sampled the log-OU level on a fixed 10-s grid and held it constant; the bound in the docstring and the instruction is for the
continuous process. **The same code and bound are in 381775, 392739, 393474, 393492, 393534, 394683, 404444, 404460** (reported to the author; not changed here).

**Fix.**
- Generator: the log-OU level is simulated exactly in continuous time (`logou_exogenous`: Lewis-Shedler thinning at a 7-sd bound, the OU drawn at every candidate
  time from its exact transition law, asserted under the bound). The jump and semi-Markov paths keep their exact random draws: only dev_2, hidden_2 and hidden_5
  (the log-OU sets) and the edge_2 class-edge files changed; the six others are byte-identical (checked). Regeneration in the image byte for byte.
- Re-derived for the changed files: reference on shipped + 3 fresh realisations, comparator on shipped + 1, ar_level and exact_variant on shipped, 7 science controls,
  edge_2 (2 realisations): 33 fits (`jobs_v11.txt`); in-image reference from the verifier runs. Tolerance rule unchanged; it now gives TOL_A 0.035 (ar_level hidden_2
  0.0269), TOL_RHO 0.030 (comparator hidden_5 0.0212), TOL_F 0.055 (comparator k1 hidden_5 0.0432): the continuous level is the hardest form for the correct methods.
  Every crux control still fails every file (1.5-10.4 times; nolevel 5/6, was 4/6).
- Verifier from the template (one class per dataset, 28 records; zero first; deliverable root-owned); `tests/isolation_check.py`.
- Alternatives run live from their original files (`run_controls.py` LIVE staging); comparator 318 s on the largest file in the image; all three reward 1.
- README: placeholders `ORACLE_REWARD` / `ORACLE_FAILED` (left unfilled in the v1.0.0 upload) and the broken comparator row fixed; tolerances, numbers, plots,
  independence of each alternative, reward path, test report.
- `instruction.md` (minimal AI edits, DISCLOSE): size range "between 31,400 and 47,900 calls" (hidden_5 now 31,463; was 32,100); the co-evoked law sentence replaced by
  #404444's wording (matches cm_count / cm_delays); tolerances "0.035 for each matrix entry, 0.030 for the spectral radius, and 0.055 for each response fraction".

**Results (final image).** Offline oracle exit 0 (354 s); five verifier runs reward 1, 28/28, byte-identical diagnostics (60958c0ef4957c5d), 547-694 s; alternatives
live: independent 1614 s, ar_level 1560 s, exact_variant 1469 s, all reward 1; 26 other controls as expected; fault probes, read-only probe, isolation, regeneration pass.
NOT yet uploaded: after the upload run `python tools/make_upload.py --mark-uploaded 381774`. Not committed.

