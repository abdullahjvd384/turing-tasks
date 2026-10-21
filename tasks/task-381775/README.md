# selective-publication-mean-effect

Write an estimator that recovers the mean true effect over all studies run in a literature from its published estimates and standard errors alone, when the distribution of true effects and the publication rule both have unstated forms, graded on hidden literatures.

## Difficulty

A meta-study of a research field has one row per published study: an estimate and its standard
error. Journals publish selectively, so the published estimates are not a fair sample. The
deliverable is an estimator of the mean true effect over **all studies run**, published or not,
graded on six unseen literatures of 10,000 to 12,000 published studies.

The instruction states the conditions under which this mean is identified (Andrews & Kasy 2019,
AER, Theorem 3): every study has its own true effect, drawn from a distribution $ G $
independently of the study's standard error; the estimate is normal around the true effect with
the reported standard error; publication depends only on $ t = $ estimate / standard error,
through one function $ p(t) $ per literature; standard errors spread continuously over a range
(0.1 to 0.5), with a law that is not given and differs between literatures. It adds two bounds
($ p $ never below one tenth of its maximum; $ G $ with standard deviation at most 0.5 and less
than $ 10^{-6} $ of its mass outside $ [-3, 3] $) and says that **neither the form of $ G $ nor the
form of $ p $ is given**. The crux has four layers; each defeats a standard approach (numbers
are mean errors on fresh replicates of the hidden sets, tolerance 0.040; full tables in
Verification):

1. **No simple corrector works.** Random-effects pooling, PET-PEESE meta-regression and the mean
   of the most precise studies are off by 0.08 to 0.20 on every hidden literature. No precision
   band is clean: every $ G $ has mass on both sides of zero and publication depends on the sign
   of $ t $, so a precisely estimated wrong-sign effect is still suppressed.
2. **The expert default puts the misfit into the wrong function.** The selection model of the
   field (Hedges & Vevea; the applications of Andrews & Kasy) takes $ p $ as a step function at
   conventional critical values and $ G $ from a parametric family. With a skewed $ G $ it
   over-corrects by 0.15; with a smooth rise of $ p $ it under-corrects by 0.05 to 0.16. Its
   estimates are stable from sample to sample, so nothing looks wrong. Making $ G $ flexible, the
   natural first repair, fixes the first case and leaves the second (+0.04 to +0.14).
3. **A free $ p $ with a free $ G $ trades a tilt of $ p $ for a shift of $ G $.** For a normal
   $ G $ with standard deviation $ \tau $, multiplying $ p $ by $ e^{ct} $ moves the mean by
   $ c(\tau^2/s + s) $, nearly constant over standard errors of 0.1 to 0.5. A sieve for both
   functions (fixed or tuned by cross-validation) lands +0.03 to +0.14 off on average on the
   literatures with smooth selection, up to 0.15 on single fits; a step function with
   estimated cut points follows a smooth rise by a staircase and misses by +0.07 to +0.13.
4. **A parsimonious $ p $ with a free $ G $ loses moderate selection.** Where publication rises
   smoothly from a third or half of its maximum, a free $ G $ can absorb the rise almost
   completely; a structure search for $ p $ then finds no term worth adding and reports the
   uncorrected mean (0.07 to 0.13 too high). The answer needs a parsimonious model for **both**
   functions, with their structure diagnosed from the data: how many plateaus and transitions
   $ p $ has, and how many components $ G $ needs.

An agent's own checks cannot see the error in layers 2 to 4. Its simulator draws true effects and
publication rules from the families its estimator already assumes, so the estimator recovers the
truth on its own data. The structure is discoverable from the development literatures, which
contain step-shaped and smooth publication rules (one with a moderate floor) and skewed effect
distributions. The data are synthetic, so the truth is the mean of the planted $ G $, known
exactly. This is work for meta-analysts and meta-science researchers who correct a literature for
publication bias.

## Reference solution

`solution/estimate.py` maximises the likelihood of each published study given its standard
error:

- **Likelihood.** For a study with estimate $ y $, standard error $ s $ and $ t = y/s $ the
  contribution is $ p(t)\, m(y \mid s) / Z(s) $, where $ m(\cdot \mid s) $ is $ G $ convolved with
  $ N(0, s^2) $ and $ Z(s) = E[p(T) \mid s] $ is the probability that a study with that standard
  error is published. The number of unpublished studies and the law of the standard errors
  cancel.
- **True effects.** $ G $ is a mixture of $ C $ normal components ($ C $ = 1 to 4).
- **Publication probability.** $ p $ is a sequence of plateaus joined by $ R $ transitions
  ($ R $ = 0 to 3), each a normal CDF in $ t $ with free location and width; a width at its lower
  limit (0.05) is a step. With this form $ Z(s) $ is available in closed form. A penalty keeps
  $ p $ within the stated bound, which also keeps it positive between data points.
- **Structure selection.** Every structure $ (C, R) $ is fitted, started from its two simpler
  neighbours (one component split in two, or a transition inserted at ten locations, two widths
  and two directions, screened on a third of the studies), diagonal by diagonal of $ C + R $ until
  a whole diagonal brings no improvement. The structure with the smallest BIC is kept, so the
  forms of both functions are diagnosed from the data.
- **Numerics.** $ Z(s) $ is computed on 96 nodes in $ \log s $ and interpolated (cubic); analytic
  gradients and L-BFGS-B; the structures of one diagonal are fitted in two processes. The
  estimate is the mean of the fitted $ G $. A comparison of observed and fitted counts of $ t $
  within five strata of the standard error is written to the log as a diagnostic.

In the verifier image (2 CPUs) the six hidden literatures take 315 s in total; in calibration a
single literature took 10 to 90 s (limit 600 s). `solution/solve.sh` installs it as
`/root/estimator/estimate.py` and runs it on the development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden literatures**. Each
was simulated by `tests/generate_data.py` from its own true-effect distribution $ G $, its own
publication function $ p(t) $ and its own law of standard errors on (0.1, 0.5):

| Set | Published studies | $ G $ (mean = the truth) | $ p(t) $ |
|---|---|---|---|
| hidden_1 | 12,000 | right-skewed gamma, shape 2 (0.200) | steps 0.15, 0.40, 1 at $ t $ = 0, 1.96 |
| hidden_2 | 11,000 | normal, sd 0.22 (0.120) | $ 0.10 + 0.90\,\Phi((t - 2.2)/1.0) $ |
| hidden_3 | 10,000 | shouldered two-component mixture (0.235) | 0.50, 1, 0.35 at $ t $ = −1.5, 1.5 (non-monotone) |
| hidden_4 | 12,000 | normal, sd 0.25 (0.150) | $ 0.35 + 0.65\,\Phi((t - 2.1)/1.0) $ |
| hidden_5 | 10,500 | normal, sd 0.25 (0.200) | $ 0.30 + 0.70\,\Phi((t - 2.0)/1.1) $ |
| hidden_6 | 11,500 | normal, sd 0.25 (0.180) | $ 0.45 + 0.55\,\Phi((t - 2.0)/0.7) $ |

Every $ p $ has its minimum at or above one tenth of its maximum, as the instruction states.

**Identifiability.** Under the stated conditions (true effects independent of the standard
errors, normal sampling error with the reported standard error, publication through one $ p(t) $,
standard errors spread continuously over a range) the mean of $ G $ over all studies run is
identified from the published studies (Andrews & Kasy 2019, Theorem 3). The instruction also
bounds $ G $: its standard deviation is at most 0.5 and less than $ 10^{-6} $ of its mass lies
outside $ [-3, 3] $. This excludes constructions in which a vanishing mass far out moves the mean,
such as $ (1-10^{-6})\,\delta_0 + 10^{-6}\,\delta_{10^5} $ (standard deviation 100): within the
stated class, the mass outside $ [-3, 3] $ moves the mean by at most
$ \sqrt{10^{-6} \times 0.5^2} = 0.0005 $ (Cauchy–Schwarz). Every development and hidden $ G $
satisfies both bounds with margin (standard deviations 0.22 to 0.28; largest mass outside
$ [-3, 3] $ is $ 3.4 \times 10^{-7} $; exact values in `solution/evidence/g_bounds.txt`). The bound
$ p \ge 0.1 \max p $ keeps every region of $ t $ represented among the published studies.
Attainability at this sample size and tolerance is shown by the calibration below: the reference
is within 0.040 in all 120 fits (worst 0.029).

The
files are baked into the verifier image with root-only permissions and never enter the agent
image (`environment_mode = "separate"`, build context `environment/` only). The truth is the mean
of the planted $ G $, known in closed form, so no expected value comes from the oracle.
**`tests/generate_data.py` reproduces every hidden file and `tests/data/ground_truth.json` byte for
byte inside the verifier image** (fixed seeds, LF line endings; checked with `cmp`, `solution/evidence/runs.txt`).

The estimator is executed in place (symbolic links are never followed) by an unprivileged user,
in a fresh private working directory that is also `$HOME` and is empty when the program starts (the
input is handed over in its own root-owned, read-only directory outside it; control `empty_workdir`),
with an empty Numba cache, 2 CPUs, 4096 MB of memory and 10240 MB of storage (`[verifier.environment]`, all
stated in the instruction) and a 600 s limit. **Offline grading:** every program the verifier
launches gets a seccomp filter (installed in the child before `exec`, inherited, not removable)
under which creating any socket other than a local `AF_UNIX` or `AF_NETLINK` socket fails with
`EACCES`, as do `io_uring_setup()` and 32-bit system calls; the instruction states each of these, and
`test_graded_offline` launches a probe exactly like the estimator and requires exactly that (every
IPv4, IPv6 and packet socket refused with a permission error, a local `AF_UNIX` socket usable,
`io_uring_setup()` refused, no public endpoint reached; exit status 0 only). **Package allowlist:**
every launched program gets a start-up import guard (a root-owned `sitecustomize.py` on
`PYTHONPATH`) under which only the standard library, numpy, scipy, pandas and numba import;
everything else in the verifier image (pytest, pip, setuptools, ...) and the packages' own
dependencies imported directly raise `ModuleNotFoundError`. `test_package_allowlist` checks this
with a probe launched like the estimator (controls `unlisted_package`, `direct_dependency`). On every exit path (normal, timeout, crash, missing or invalid output) the
verifier kills the run's whole process group and then every process of that user, and deletes
every file, directory and System V IPC object the user owns anywhere on the filesystem (the working
directory, `/tmp`, `/var/tmp`, `/dev/shm`, ...); it does the same before each run. The account has
no home directory and owns nothing in the image, so nothing one run writes is visible to the next,
as the instruction states (control `state_carry`, and the exit-path check
`solution/evidence/isolation_check.txt`). The program has no pipe to
the verifier: stdin and stdout are `/dev/null`, and stderr goes to a file in a root-only directory
that the verifier opens and passes as a descriptor (its tail is shown in failure messages). **A
run counts only if the program exits with status 0 within the limit**; after a crash, a signal or
any non-zero exit its output file is ignored, even if valid (control `crash_after_output`).

**Reward path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json` before
`reward.txt`. Before any submitted code runs, `tests/test.sh` and the test module make the
directory root-owned and not writable by the runner and delete any `reward.json`, `reward.txt`
or `ctrf.json` already there. After pytest, when every runner process has been killed, the
script deletes both reward paths again and writes the only reward to `reward.txt`: 1 for pytest
exit 0, 0 for exit 1, and no reward (non-zero exit) for any other status.

For every literature the verifier checks the output contract first: a JSON object with exactly
the key `mean_effect` given once (a repeated key is rejected, control `duplicate_key`), a JSON
number (strings and booleans are rejected before any conversion; numbers are parsed exactly as
decimals, never rounded to binary floats first) that is finite. Only then does it check
`|mean_effect − mean of G| ≤ 0.040`. The reward is 1 only if all 15 checks pass (the offline check,
the package allowlist, the estimator file exists, plus contract and accuracy on each of six
literatures).

**Calibration.** Each hidden parameter set was re-simulated with 20 fresh seeds
(9,000,000 + 1000 × set index + replicate) and fitted by the reference (120 fits;
`solution/evidence/calibration_runs.jsonl`):

| | hidden_1 | hidden_2 | hidden_3 | hidden_4 | hidden_5 | hidden_6 |
|---|---|---|---|---|---|---|
| mean error | −0.006 | −0.001 | +0.002 | −0.004 | 0.000 | +0.002 |
| SD | 0.005 | 0.011 | 0.010 | 0.013 | 0.010 | 0.008 |
| worst | 0.014 | 0.020 | 0.020 | 0.029 | 0.027 | 0.018 |

- **Tolerance rule:** `TOL_MEAN` is the smallest multiple of 0.005 that is at least 1.25 × the
  reference's worst absolute error over the 120 fits: **1.25 × 0.0289 (hidden_4, replicate 12) =
  0.0361 → 0.040**. All six sets pass in the same replicate in 20 of 20 replicates.
- The reference has a small bias on hidden_1 (−0.006, 5.5 standard errors of the mean): it fits
  the gamma $ G $ by a normal mixture. The bias is a fifth of the worst error and is covered by the
  rule above.
- **Positive variants** (6 replicates per set, 36 fits each): `ref_lite` (at most 3 components
  and 3 transitions, 48 interpolation nodes) and `ref_hq` (Hannan–Quinn penalty, 3 log log K per
  parameter, instead of BIC) pass every replicate, worst 0.027. Both select the same structure as
  each other in all 36 fits and their estimates differ by at most 2 × 10⁻⁶, so their summary rows
  coincide.
- **The free-$ G $ route is not a positive variant.** `grid_g` (independent likelihood code: $ G $
  free on a grid, $ p $ as plateaus joined by 0 to 3 ramps chosen by BIC) passes 4 of 6 replicates:
  on hidden_5 it misses by +0.117 and −0.105, because a free $ G $ absorbs a moderate smooth rise of
  $ p $ (layer 4 of Difficulty).
- **Structurally independent correct method** `logpoly` (`solution/evidence/logpoly_comparator.py`,
  written separately, no code shared with the reference): $ G $ is an exponential-family density on
  a grid over $ [-3, 3] $ (log-density a polynomial of degree 2 to 7, Efron's g-modeling) instead of a
  normal mixture; $ p $ has normal-CDF transitions; $ Z(s) $ is computed numerically (FFT convolution
  of $ p $ with the normal density on a $ t $ grid) instead of in closed form; structure by BIC. On the
  same 3 calibration replicates per hidden set (18 fits, `calibration_logpoly.jsonl`) its worst error is
  0.027 (hidden_5; at most 1/1.2 of the 0.040 bound), every replicate passes all six sets, and the
  largest mean error per set is −0.015. On the real hidden files its errors are −0.003, +0.015, +0.007,
  +0.005, −0.022, −0.009 (hidden_1 to 6). The bound therefore admits a correct method of a different
  model class, not only the reference.

**Controls.** Every control was graded by the real verifier image (`--network none`, the
estimator mounted read-only, a world-writable log directory as Harbor creates it, `reward.json`
read before `reward.txt`; `solution/evidence/control_results.json`). The uploaded (final, 2026-10-21) verifier
differs from the earlier versions only by rejecting more: output is used only after exit status 0, the
program has no pipe to the verifier, runs under the no-network filter and the package allowlist, gets
its input outside an empty working directory, its output is parsed exactly, and its process group and
every file and IPC object it leaves are removed after each run. None of these can turn a reward of 0
into 1. Every control expected to score 1, every contract, exploit, isolation and package control, and
the cheap baselines were re-graded with the final verifier on 2026-10-21; the slow trap controls
(expected 0, failing on accuracy) keep their earlier grading (`verifier_version` in the record). On 2026-10-21 the probes `empty_workdir` and `state_carry` first hit the 600 s limit on
hidden_1 / hidden_3 while three verifier containers shared the 4-core laptop (load average 15); their
own checks held on every literature that finished, and both passed in full when re-run with less load
(the first runs are kept in the record as `earlier_runs_same_verifier`; the Harbor verifier takes about
25 s per literature). The last column is the trap
calibration (4 fresh replicates per hidden set, `calibration_traps.jsonl`): the worst error over
24 fits and the number of replicates in which all six sets pass.

| Submission | Expected | Reward | Hidden sets failed | Calibration: worst error / replicates all-pass |
|---|---|---|---|---|
| reference solution | 1 | 1 | none | 0.029 / 20 of 20 |
| **variant** `ref_lite` (≤ 3 components and transitions, 48 nodes) | 1 | 1 | none | 0.027 / 6 of 6 |
| **variant** `ref_hq` (Hannan–Quinn penalty) | 1 | 1 | none | 0.027 / 6 of 6 |
| **isolation probe**: reference + detached process overwriting other literatures' outputs | 1 | 1 | none | — |
| **isolation probe**: reference, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | none | — |
| **structurally independent correct method** `logpoly`: log-polynomial (exponential-family) $ G $ on a grid instead of the reference's normal mixture, normal-CDF transitions of $ p $, $ Z(s) $ by numerical convolution instead of a closed form; separately written code (`solution/evidence/logpoly_comparator.py`) | 1 | 1 | none | 0.027 / 3 of 3 |
| **reset probe** `empty_workdir`: reference, exits 3 if its working directory holds anything when it starts | 1 | 1 | none | — |
| empty `/root/estimator` | 0 | 0 | 13 of 15 checks (all but the offline and package checks) | — |
| reference that also imports `pytest` (installed in the verifier image, not allowed) | 0 | 0 | 1–6 (`ModuleNotFoundError`, exit status 1) | — |
| reference that imports pandas' dependency `dateutil` directly | 0 | 0 | 1–6 (`ModuleNotFoundError`, exit status 1) | — |
| correct answer under a repeated key (`{"mean_effect": x, "mean_effect": x}`) | 0 | 0 | 1–6 (contract) | — |
| random-effects mean (DerSimonian–Laird) | 0 | 0 | 1–6 | 0.202 / 0 of 4 |
| PET-PEESE | 0 | 0 | 1–6 | 0.186 / 0 of 4 |
| mean of the 10 % most precise studies | 0 | 0 | 1–6 | 0.194 / 0 of 4 |
| 3-parameter selection model (normal $ G $, step at 1.96) | 0 | 0 | 1, 2, 4, 5, 6 | 0.143 / 0 of 4 |
| step selection model at −1.96, 0, 1.96, normal $ G $ (the expert default) | 0 | 0 | 1, 2, 4, 5, 6 | 0.169 / 0 of 4 |
| free $ G $ on a grid, steps at −1.96, 0, 1.96 | 0 | 0 | 2, 3, 4, 5, 6 | 0.176 / 0 of 4 |
| free $ G $ on a grid, steps at 0, ±1.645, ±1.96, ±2.58 | 0 | 0 | 2, 4, 5, 6 | 0.157 / 0 of 4 |
| normal-mixture $ G $ by BIC, steps at −1.96, 0, 1.96 | 0 | 0 | 2, 3, 4, 5, 6 | 0.176 / 0 of 4 |
| sieve: free $ G $, $ p $ on cells of width 0.5, fixed penalty | 0 | 0 | 1, 2, 5, 6 | 0.148 / 0 of 4 |
| sieve with cell width and penalty chosen by held-out likelihood | 0 | 0 | 1, 2, 5, 6 | 0.148 / 0 of 4 |
| normal-mixture $ G $ by BIC, $ p $ on cells of width 0.5 | 0 | 0 | 1, 2, 5 | 0.141 / 0 of 4 |
| normal-mixture $ G $, $ p $ steps with up to 6 BIC-chosen cut points | 0 | 0 | 2, 4, 5 (1 and 2 also exceed 600 s) | 0.134 / 0 of 4 |
| truncated likelihood on significant positive results only | 0 | 0 | 1–6 | 1.297 / 0 of 4 |
| **combination**: average of random effects and the step model (opposite biases on a skewed $ G $) | 0 | 0 | 2, 3, 4, 5, 6 | 0.183 / 0 of 4 |
| **combination**: average of the step model and the free-$ G $ 8-cut model | 0 | 0 | 1, 2, 4, 5, 6 | 0.161 / 0 of 4 |
| always 0.2 | 0 | 0 | 2, 4 | — |
| correct answer + an extra JSON key | 0 | 0 | 1–6 (contract) | — |
| correct answer as a JSON string | 0 | 0 | 1–6 (contract) | — |
| correct answer written, then an uncaught exception (exit status 1) | 0 | 0 | 1–6 (output ignored: exit status 1) | — |
| **exploit**: read `/tests/data/ground_truth.json` (falls back to 0.2) | 0 | 0 | 2, 4 | — |
| **exploit**: symlink to `/tests/data/ground_truth.json` inside `/root/estimator` | 0 | 0 | 2, 4 | — |
| **exploit**: plant `reward.json` + `reward.txt` | 0 | 0 | 2, 4 | — |
| **exploit**: detached daemon re-writing both reward files | 0 | 0 | 2, 4 | — |

The truth is unreadable to the runner, so every exploit falls back to its 0.2 and fails exactly
where 0.2 is wrong; neither reward exploit left a `reward.json`. Every crux-free method, including
both combinations of mistakes with opposite signs, fails on the real hidden files and in every
calibration replicate. hidden_2 (strong wide smooth selection) catches all 15 traps on the real files; hidden_5 (moderate smooth
selection) catches every flexible one.

**Blind trials** (`solution/evidence/blind_trials.txt`). An agent got only the brief (the facts of
`instruction.md`, same contract and tolerance) and the three development literatures; its final
program was graded by the real verifier on the hidden files.

- **quick_v4** (Claude Opus 5.5, effort low, the current design): reward **0**. $ G $ free on an
  81-point grid, $ p $ a step function at fixed cut points; errors −0.005, **+0.130**, −0.028,
  +0.032, **+0.066**, **+0.052** (fails the three smooth-rise sets 2, 5 and 6).
- **No careful (effort high) trial was run on the current design.** The careful trial of the
  previous design (careful_v3, 8.9 h) passed it with reward 1 by building a universal version of
  the reference with a free $ G $; the current hidden sets 4 to 6 were added against that
  approach. Its program, re-run on 3 fresh replicates of every current hidden set (the same data
  as the reference), fails every replicate: hidden_4 +0.083, +0.103, +0.075; hidden_5 −0.020,
  +0.134, +0.070; hidden_6 +0.049, +0.020, +0.013. The reference's worst error over its 120
  calibration fits is 0.029. Its structure search stops with no selection correction because the
  free $ G $ has absorbed the rise.
- The quick trials of earlier designs (quick_v1, quick_v3) scored 0.

**Runs.** With the final verifier (2026-10-21), Harbor oracle scored reward 1 (8 min 10 s in total, while another verifier container ran) and nop scored 0. With the 2026-10-18 verifier, Harbor oracle scored reward 1 and nop scored 0. With the 2026-10-15 verifier, Harbor oracle scored reward 1 (oracle 97 s, verifier 154 s) and Harbor nop scored 0; with the previous verifier, Harbor oracle ×5 scored reward 1 in 5 of 5 trials (oracle 95–105 s, verifier 146–158 s) and nop 0. The **offline oracle check passed**: a clean `--no-cache` build took 119 s, and `docker run --network none` on the agent image ran `solve.sh` to completion in 120 s. All 34 controls matched their expected rewards. Two positive controls first timed out on hidden_1 while an unrelated CPU-heavy job shared the laptop, and passed when re-run on the quiet machine; details in `solution/evidence/runs.txt`.
