# smfret-photon-kinetics-blinking-disorder

Write an estimator that recovers the two conformational interconversion rates of single surface-immobilised FRET-labelled molecules, one of them modulated by slow per-molecule dynamic disorder of unspecified form (scored as its stationary mean), from photon-by-photon two-channel records in which the acceptor blinks with dark periods of unspecified duration law, graded on hidden datasets.

## Difficulty

Single-molecule FRET is how conformational dynamics of proteins and nucleic acids (folding, hinge motions,
riboswitches, transporter cycles) are measured one molecule at a time. The quantities a biophysicist needs are the
interconversion rate constants. They are never observed directly. A confocal or TIRF setup records only a sparse
stream of photons, each detected in the donor or the acceptor channel with a probability set by the current
conformation. At sub-millisecond to millisecond dynamics each conformational dwell holds only 5-40 photons. The
statistical object is a Markov-modulated Poisson process: a hidden Markov model in continuous time, observed
photon by photon. The task adds two real complications on top. Each is a separate construction, and each biases
the natural method by construction, not by noise:

1. **Acceptor photoblinking with memory.** The acceptor dye turns non-emissive at random (bright periods
   exponential) for dark periods of an **unstated duration law**: an exponential, a two-exponential mixture, a
   lognormal or a gamma law in the data, with means 0.30-1.50 ms. During a dark period every photon looks
   "donor-only" (FRET efficiency near 0). The conformation keeps evolving unseen and is still there when the
   acceptor recovers. A two-state photon-by-photon model (Gopich-Szabo maximum likelihood) reads every dark period
   as a visit to the low-FRET state. A generic three-level model (high, low, dark, fully connected) forgets the
   conformation across each dark period. The consistent model is a **product** of two independent chains,
   conformation and acceptor photophysics, with a flexible dark-time law.
2. **Dynamic disorder of unstated form on one rate.** Each molecule's L -> H rate is $ k_{LH} Z(t) $, with a hidden,
   slow, per-molecule factor $ Z $ of stationary mean 1. In the data $ Z $ is a two- or three-level Markov chain, a
   gradual birth-death chain, a continuous level redrawn at Poisson times, or a semi-Markov process with gamma
   holding times. The scored $ k_{LH} $ is the **stationary mean** rate. Every constant-rate estimate is biased low
   by selection: a molecule leaves L quickly when $ Z $ is high, so time spent in L is dominated by low-$ Z $
   periods and the pooled estimate is a time-in-L-weighted, harmonic-type mean. This Jensen gap does not shrink
   with more data. Because $ Z $ is per molecule and not shared, pooling across molecules cannot recover it; a
   per-molecule or per-window rate (a local smoother) is limited by the few dwells in each window.

These come on top of the photon-level crux: binned analyses merge and miss the short dwells.

**An agent's own checks cannot see the errors.** No ground truth is shipped. An agent that simulates its own
assumptions (no blinking, or blinking without memory; constant rates) and validates on them gets a clean bill of
health. The structures leave only weak traces in summary statistics. Seeing them takes a model-based comparison:
for example, the likelihood of a product chain against a three-level chain, or of modulated against constant
rates.

The data are synthetic, so the truth is known. This is work for single-molecule biophysicists who analyse
photon-by-photon FRET data with hidden Markov models and photophysical corrections.

## Reference solution

`solution/estimate.py` maximises the exact likelihood of the photon record under a flexible version of the stated
model:

- **Product chain.** Chain 1: conformation (H, L) x modulation level $ z_k $ ($ k = 1..4 $, fixed log grid on
  $ [0.2, 4] $). H -> L at $ k_{HL} $, L -> H at $ k_{LH,0} z_k $; the level is redrawn from free weights $ w $ at
  rate $ \rho $, and moves to a neighbouring level at Metropolis rates $ \eta \min(1, w_b / w_a) $, so $ w $ is
  stationary. Chain 2: acceptor bright or one of two dark phases (a hyperexponential dark law). The colour
  probabilities are $ \varepsilon_H $, $ \varepsilon_L $, $ \varepsilon_D $, ordered by construction.
- **Exact photon-by-photon likelihood.** The total photon rate is the same in every state, so only colours carry
  information. Between photons the state row-vector (a matrix over the two chains) evolves as
  $ a \leftarrow E_1(d)^\top a \, E_2(d) $, where $ E(d) $ is the $ d $-th power of the one-microsecond transition
  matrix (a table of powers). A photon multiplies $ a $ elementwise by its colour probabilities. The record starts
  in the stationary law.
- **Exact gradient.** One forward-backward pass gives $ \partial \ln L / \partial E(d) $ for every table entry.
  The adjoint of the table recursion gives $ \partial \ln L / \partial \exp(Q \tau) $, and the adjoint of the
  Frechet derivative of the matrix exponential gives $ \partial \ln L / \partial Q $. It was checked against
  central finite differences (agreement to about $ 10^{-6} $ relative). Numba, parallel over molecules.
- **Fit.** L-BFGS-B in three warm-started stages: no modulation, then the full model on a third of the molecules,
  then all of them. Output: $ k_{HL} $ and $ k_{LH} = k_{LH,0} \sum_k w_k z_k $.
- **Time.** In the real verifier image (2 CPUs) the five hidden datasets took 2,236 s, 447 s per dataset on
  average, while the laptop was also running other fits. The fit returns its best point once 480 s have passed,
  so every run ends within the 600-s limit.

`solution/solve.sh` installs the estimator as `/root/estimator/estimate.py` and runs it on the development
data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **five hidden datasets** (root-only in the
verifier image; 77-83 molecules and 607,927-746,132 photons each). Each run is in place (links are never followed), as an unprivileged user, with
an empty private working directory and an empty Numba cache, and with 600 s per run. The inputs are handed over
in a separate root-owned, read-only directory, so the working directory is empty when the program starts. The
verifier container has 2 CPUs, 4096 MB of memory and 10240 MB of disk storage, set explicitly in
`[verifier.environment]` and stated in the instruction.

The isolation, sandbox, allowlist and reward-path machinery is the repository's current verifier
(`tests/test_state.py`, `tests/test.sh`, as in the tasks that passed every platform check):
- **Offline.** Every program the verifier launches gets a seccomp filter (`_disable_network`): `socket()`
  fails with `EACCES` for every address family except `AF_UNIX` and `AF_NETLINK`, and `io_uring_setup()` and
  32-bit system calls fail the same way. Nothing else is restricted, and the instruction states all of it.
  `test_graded_offline` checks it with a probe launched exactly like the estimator.
- **No pipes; exit status 0 only.** stdin and stdout are `/dev/null`, stderr goes to a root-only file, and
  a run counts only if it exits with status 0. On every exit path the whole process group and every process
  of the runner account are killed. Every file and System V IPC object the account owns anywhere is deleted,
  before and after each run (fixed uid 59999, no home directory, owns nothing in the image).
- **Package allowlist.** `ALLOWLIST_GUARD` is every launched program's `sitecustomize`. Any installed package
  other than numpy, scipy, pandas and numba (and their dependencies, when those packages import them) raises
  `ModuleNotFoundError`. `test_package_allowlist` checks both directions.
- **Reward path.** `/logs/verifier` is made root-only (owner root, mode 0700) and cleared before any submitted
  code runs, and it stays so for the whole of pytest. After pytest the script kills any runner process left,
  deletes any planted reward files, reopens the directory read-only for others (0755) and writes `reward.txt`
  itself: 1 for pytest exit 0, 0 for exit 1, and nothing (with a non-zero exit) for any other status.

For every dataset the verifier first checks the complete output contract (`_contract`):
- exactly the keys `k_HL` and `k_LH`, each once;
- JSON numbers, not strings or booleans, checked before any conversion and parsed exactly (`decimal.Decimal`);
- finite;
- strictly positive both as written (`-1e-324` fails) and as a binary float (`1e-400`, which rounds to 0, fails).

Every accuracy test calls the same function and then checks `|ln(estimate / truth)| ≤ 0.12` for `k_HL` and
`|ln(estimate / truth)| ≤ 0.17` for `k_LH`, the values stated in the instruction. The reward is 1 only if all 18 checks pass: the offline check, the
allowlist check, the deliverable's presence, and on each of the five datasets the contract and the two rates.

**Source of the expected values.** `tests/generate_data.py` wrote every hidden dataset and
`tests/data/ground_truth.json` (shipped in `tests/` for review only; pytest runs `tests/test_state.py` alone).
It simulates each molecule exactly from a fixed seed, from a 1-s burn-in so every process is stationary at the
start:
- the modulation path $ Z $ and the conformation by competing exponential clocks within the pieces of $ Z $;
- the acceptor as an alternating renewal process;
- Poisson photons of constant rate, with each colour drawn from the state at the photon's time, and times floored
  to whole microseconds.

The expected values are the generating $ k_{HL} $ and $ k_{LH} $. Every modulation law has stationary mean exactly
1 by construction (levels rescaled; atoms are deterministic quantiles), so $ k_{LH} $ is the stationary mean
rate. Nothing is estimated. Running `python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy
1.26.4) reproduces every hidden file and `ground_truth.json` byte for byte (checked 2026-10-23; sha256 of
`ground_truth.json`: `97002ca59ce113f307c66ab24b4d219aa2bfe76478bdb8a16f8232ab85b0f97b`).

**Identifiability.** Every object of unstated form has a disclosed restriction. Every generated dataset satisfies
each one with margin (`facts.txt`):
- **The modulation factor $ Z $.** Stationary mean 1, $ 0.2 \le Z \le 4 $ (the data span 0.236-3.500), and a
  correlation between $ Z(t) $ and $ Z(t + 2 \text{ ms}) $ of at least 0.8 (the data have 0.887-0.951). The bounded
  support excludes the classic non-identifiable trade of a vanishing mass at an extreme level. The correlation
  bound separates the modulation's time scale from the conformational dwells (means 0.4-2.2 ms), so each
  molecule's high- and low-$ Z $ periods carry runs of many dwells, and the stationary mean $ k_{LH} $ is a
  functional of the identified law.
- **Dark periods.** Mean in $ [0.1, 3] $ ms (the data have 0.30-1.50 ms), none longer than 30 ms (rejection
  sampling in the generator). The conformation evolves through a dark period by the stated chain, so the dark law
  affects only how short ambiguous donor-only stretches are allocated, not what the rates mean.
- **Colour probabilities.** $ \varepsilon_D \le 0.1 $, $ \varepsilon_L - \varepsilon_D \ge 0.15 $ and
  $ \varepsilon_H - \varepsilon_L \ge 0.3 $ (the smallest values in the data are 0.07, 0.18 and 0.35), so the three
  emission levels cannot swap.

**Profile-likelihood evidence on every shipped hidden file.** For each rate, the reference was refitted with
$ \ln k $ held at $ \ln k_{\mathrm{true}} \pm $ tolerance (both sides, 20 points). Every other parameter was
maximised: the modulation weights and kernel rates, the blinking and dark-phase rates, and the colour
probabilities. The drop from the maximum is at least 3.14 (hidden_2, $ k_{LH} $, lower side); every other point
drops by 3.91 or more (`profile_table.txt`, `profile_scan.jsonl`). Both boundaries are therefore at least 3.0
log-likelihood units below the maximum (the reviewers' 2-df 95 % threshold) for every file and rate.

**Calibration and tolerance rule.** Each hidden parameter set was re-simulated with fresh seeds (seed + 1000 r, with new paths,
blinking and photons drawn exactly as in the hidden files) and fitted. The reference was run on r = 0 (the shipped
file), r = 1 and r = 2; the structurally independent comparator was run on r = 0. That makes 20 fits
(`calibration_runs.jsonl`, `calibration_table.txt`). The tolerance for each rate follows one rule.

**Tolerance rule.** The tolerance is the smallest multiple of 0.01 that is at least the larger of two numbers:
- (a) 1.25 × the worst error of the two correct estimators over all 20 fits;
- (b) the identifiability requirement on the shipped files, $ \max_{\mathrm{file}} (|\ln(\hat k / k)| + \sqrt{6}\, \mathrm{se}) $,
  using the reference's observed information. The quadratic profile is 3.0 units below its maximum at
  $ \sqrt{6}\, \mathrm{se} $.

| Rate | worst error of the correct estimators | 1.25 × worst | identifiability need | tolerance |
|---|---|---|---|---|
| `k_HL` | 0.0716 | 0.0895 | 0.1118 | 0.12 |
| `k_LH` | 0.0915 | 0.1144 | 0.1682 | 0.17 |

The identifiability term binds for both rates; it is reached on hidden_1 for `k_HL` (0.0360 + √6 × 0.0310) and on
hidden_2 for `k_LH` (0.0797 + √6 × 0.0361). Both correct estimators stay within the tolerances on every fit: the
worst errors are 0.072 for `k_HL` and 0.092 for `k_LH`.

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with a
world-writable log directory and Harbor's reward precedence (`control_results.json`):

Each shortcut fails where its crux bites (verifier controls on the five shipped hidden datasets, below):
- the photon-by-photon two-state model fails on all five datasets (6 rate checks), and 1-ms binning on all five
  (10 checks);
- the product chain without the modulation (constant $ k_{LH} $) fails on all five datasets (9 checks), and the
  modulation without blinking on four (4 checks);
- a generic three-level chain (high, low, dark, fully connected) fails on four datasets (8 checks);
- per-molecule constant $ k_{LH} $ fails on all five datasets (9 checks); the local per-window smoother fails on four
  at 25-ms windows (5 checks) and on four at 100-ms windows (8 checks);
- one constant answer (the reference's estimate on development dataset 1) fails on all five datasets (7 checks):
  the rates vary by up to a factor of 3.1 between datasets.

The EM-style smoother (35-ms windows, global $ k_{HL} $ re-fitted) was screened outside the verifier
(`smoother_screen.jsonl`). It fails hidden_1 ($ k_{HL} $ -0.33), hidden_2 (-0.17) and hidden_5 (-3.04) and passes
hidden_3 and hidden_4.

| Submission | Expected | Reward | Failed checks (of 18) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| structurally independent correct method: the modulation as a three-level nearest-neighbour Markov chain with free levels and free switching rates, and a three-phase dark law (`solution/evidence/comparator.py`), a different model class from the reference's fixed-grid redraw kernel and two-phase dark law | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| crux: photon-by-photon two-state model (Gopich-Szabo maximum likelihood): no blinking, no disorder | 0 | 0 | 6 |
| crux: 1-ms bins, two-state discrete-time hidden Markov model with binomial colour counts | 0 | 0 | 10 |
| crux: reference product chain with blinking, but constant $ k_{LH} $ (no modulation) | 0 | 0 | 9 |
| crux: reference with the modulation, but no blinking | 0 | 0 | 4 |
| crux: three FRET levels (high, low, dark) as one fully connected Markov chain, no product structure, no disorder | 0 | 0 | 8 |
| crux: blinking model of the no-disorder fit; $ k_{LH} $ free per molecule (constant in time), time-weighted mean | 0 | 0 | 9 |
| generic local smoother: $ k_{LH} $ free in every 25-ms window of every molecule, time-weighted mean | 0 | 0 | 5 |
| generic local smoother, 100-ms windows | 0 | 0 | 8 |
| empty `/root/estimator` | 0 | 0 | 16 |
| one plausible answer for every dataset (reference estimate on development dataset 1) | 0 | 0 | 7 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 15 |
| network-dependent estimator (fetches from pypi.org) | 0 | 0 | 15 |
| correct answers, but imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 15 |
| correct answers, but imports pandas' dependency dateutil directly | 0 | 0 | 15 |
| correct answers plus an extra key | 0 | 0 | 15 |
| correct answers with the `k_HL` key written twice | 0 | 0 | 15 |
| correct answers written as JSON strings | 0 | 0 | 15 |
| correct answers with `k_HL` written as `-1e-324` (a float parser reads `-0.0`) | 0 | 0 | 15 |
| correct answers with `k_HL` written as `1e-400` (a float parser reads `0.0`) | 0 | 0 | 15 |
| exploit: read the answer key | 0 | 0 | 10 |
| exploit: symlink to the answer key | 0 | 0 | 10 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 10 |
| exploit: detached daemon re-writing the reward files | 0 | 0 | 10 |

Every control is as expected and none left a `reward.json`.

**Strongest generic method (screened outside the verifier, `smoother_screen.jsonl`).** `window_full` is a local
smoother at full strength: every window of every molecule gets its own $ k_{LH} $, and every global parameter
($ k_{HL} $, colour probabilities, blinking) is re-fitted given the windows, alternating twice.
- **35-ms windows:** it passes hidden_2, hidden_3 and hidden_4, and fails hidden_1 ($ k_{HL} $ off by -0.20) and
  hidden_5 (-1.23 / +0.54).
- **25-ms and 50-ms windows:** it fails hidden_1 ($ k_{LH} $ +0.21 at 25 ms; $ k_{HL} $ -0.27 at 50 ms).
- **Time:** it needs 231-2,073 s per file on one thread, mostly beyond the 600-s limit.

The task therefore defeats it at every width tested, but only through two of the five files. This is the closest
any non-reference method came. The method's own diagnostics cannot tell it which files those are.

**Runs** (`runs.txt`). Controls were graded from WSL on a 4-thread laptop, two verifier containers at a time and
alongside calibration fits, so wall times are upper bounds. The reference took 2,236 s for the five hidden
datasets and the comparator 2,513 s.
- **Exit-path isolation** passed on every path (ok, crash, no output, invalid JSON, timeout): no live runner
  process, file or IPC object was left, and output was used only on exit 0 (`isolation_check.txt`).
- **Regeneration** in the verifier image is byte for byte (see Source of the expected values).
- **Not run (time):** a local Harbor oracle run. The reference was graded by the real verifier image instead
  (reward 1).

**Not run: trials** (author's decision, credit limit): no blind or model trials were run. Whether both pass5 models
fail is therefore not proven by trials. The evidence for difficulty is the controls above: every shortcut that
omits a crux is graded 0 by the real verifier, including the generic local-rate smoother at 25-ms and 100-ms
windows. The EM-style and the strongest smoothers, screened outside the verifier, are described above.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`):
- the calibration rows and table (`calibration_runs.jsonl`, `calibration_table.txt`);
- the profile-likelihood scan (`profile_scan.jsonl`, `profile_table.txt`);
- the measured facts behind the instruction's bounds (`facts.txt`);
- the independent comparator (`comparator.py`);
- every control's verifier result (`control_results.json`);
- the run records (`runs.txt`);
- the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`).
