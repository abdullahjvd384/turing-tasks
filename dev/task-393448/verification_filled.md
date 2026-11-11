The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 23,434 to 30,181 calls, 24 days,
three species), one after another, as an unprivileged user (uid 59999) with the limits the instruction states (600 s
per run, 2 CPUs, 4096 MB, 10240 MB of disk). Isolation is the repository's current verifier template
(`dev/shared/verifier_template/`): seccomp no-network filter (`test_graded_offline`), package allowlist
(`test_package_allowlist`), per-run CPU / memory / disk limits enforced (`test_run_limits`), a run that ends after the 600-s limit refused even when it exits on its own with an output (the
elapsed time is checked again at exit, together with a final limits measurement), no pipes, output used only
on exit status 0, every runner process, runner-owned file and IPC object removed before and after each run, a root-only
reward directory with a protected zero (`reward.txt = 0` from before pytest until the final verdict, rewritten on every
abort path), one pytest class per hidden dataset (34 distinct CTRF records). `_contract` checks exactly the keys
`response_matrix` (3 x 3), `response_fraction` (3) and `alarm_share` (one number), each key once, JSON numbers (not
strings or booleans) parsed exactly, finite, matrix entries non-negative, fractions and share in [0, 1]. Then every
matrix entry within `TOL_A`, the spectral radius recomputed from the submitted matrix within `TOL_RHO`, every response
fraction within `TOL_F` and the alarm share within `TOL_S` (absolute); reward 1 only if all 34 checks pass.
Per-dataset values and errors go to `/logs/verifier/diagnostics.json` (never read by Harbor).

**Source of the expected values.** `tests/generate_data.py` (shipped for review) simulates every dataset with every
call's cause known, so the truth is the generating `A`, its spectral radius and the realised shares of responses and
seet calls. Nothing is fitted. Inside the verifier image `python3 /tests/generate_data.py /tmp/regen` reproduces every
hidden file, `ground_truth.json` (sha256 3ae8c889...) and the development files byte for byte (`fault_probes.txt`).

**Tolerances.** `TOL_A = 0.070`, `TOL_RHO = 0.090`, `TOL_F = 0.085`, `TOL_S = 0.030`. Rule, fixed before the results:
the smallest multiple of the step (0.005; 0.001 for the alarm share) at least 1.25 times the worst absolute error of the
correct methods over 72 fits: the reference on the six shipped hidden files, on the three development files and on two
fresh realisations of each of the nine specifications (seed + 1000 k), and the three correct alternatives (below) on
the shipped hidden files and one fresh realisation each. 1.25 x 0.0539 = 0.0674 -> 0.070 and 1.25 x 0.0720 = 0.0900
-> 0.090 (structurally independent comparator, hidden_2), 1.25 x 0.0675 = 0.0844 -> 0.085 (approximation-free variant,
hidden_6), 1.25 x 0.0232 = 0.0290 -> 0.030 (AR-level alternative, hidden_4, which undercounts the seet calls on the
two files with the most alarms) (`solution/evidence/calibration_table.txt`). The reference alone: worst 0.050 / 0.046
/ 0.054 / 0.0072 over its 27 fits. The spread comes from the stochastic EM's dependence on its start (the seet labels
mix slowly) and from the alternatives' coarser level models; it is the reason the tolerances are as wide as they are.

**Identifiability.** The stated class: contagious calling by the stated delay family (0.3 s latency, truncated power law
to 480.3 s, $ 2 \le c_j \le 15 $ s, $ 0.5 \le \gamma_j \le 1 $), multiplied by the freeze; a flock level with the same
distribution at every time, SD at most its mean (generated 0.915-0.947) and $ \operatorname{corr}(M(t), M(t+u)) \ge
1 - u/600 $ for $ u \ge 30 $ s (generated margins +0.044 to +0.046, `level_bounds.txt`: the generated levels persist
far longer than the bound requires, time scales 100-150 min, so a solver may rely only on the bound and has to
estimate the actual persistence); a time-of-day factor varying
by at most 2.5 within 15 min (generated 2.0); hawk-alarm events exogenous given the level (no call influences them); seet labels and seet callers drawn
independently of each other from one set of species probabilities; relays with
mean at most 0.8 (generated 0.60-0.75) within 0.2-3 s; a freeze $ \psi $ that is non-decreasing, at most 0.35 for the
first 30 s (generated at most 0.241), with deficit 150-400 s (generated 253-291 s), resetting at each seet call; seet
frequencies on [6.8, 9.2] kHz, contact-call frequencies on [1.5, 9.0] kHz, both of unstated form. Four features
separate the mechanisms. (i) The frequency laws are free, so the frequencies alone cannot split the shared band; a seet
call is identified by what follows it: the near-silence of every species for minutes (ψ at most 0.35 for 30 s, a
deficit of at least 150 s), relays within 3 s, and the absence of the responses that a contact call would draw. (ii)
The level cannot change fast enough to mimic a freeze (correlation bound): in 30 s it decorrelates by at most 0.05,
while a freeze removes most calling within seconds of one call; the level's persistence in these data (estimated by
the correct methods) keeps it from absorbing the bursts of contagious calling. (iii) The responses follow every call through the delay
law, the freeze only seet calls: the many calls that are not followed by a freeze fix `A` and the delay law. (iv) The
deficit bounds keep the freeze from covering the record. Attainability on every hidden file: four correct methods with
different inference land within the tolerances on every fit (Tolerances).

**Validation runs** (final version, `solution/evidence/final_validation.txt`). Offline oracle run: the agent image
(`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256
identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 505 s
(`offline_oracle.txt`). Five verifier runs on that identical oracle artifact: reward 1 each (34 of 34 checks), 672 to 1344 s
per run of six datasets (two verifier containers at once, each on its own pair of cores), identical pytest outcomes and
byte-identical `diagnostics.json` (sha256 394032f0...; the reference uses a fixed seed). Its errors on the hidden files
in the image: at most 0.038 (matrix entry), 0.042 (spectral radius), 0.052 (response fraction), 0.0033 (alarm share).
Reward fault probes: a test module that fails to import, the test-session backstop (shortened to 20 s for the probe),
SIGTERM and SIGKILL of the verifier during the first estimator run all leave `reward.txt = 0`; the deliverable is
read-only for the runner (`fault_probes.txt`). The exit-path isolation check passes on every path (ok, crash, missing and invalid output, timeout, CPU widening, memory, disk, deleted-file disk, late exit: a valid output and exit 0 after the time limit, late disk: over the disk limit at exit) and the limits probe (`isolation_check.txt`: ALL PASS). The alternatives took independent 779 s, ar_level_variant 806 s, exact_variant 1476 s for the six files with two verifier containers at once (each run within the 600-s limit). The window controls run the same way: `window600` live (1422 s), the others by replay.

**Controls**, all graded in the real verifier image with the final code and verifier (`control_results.json`,
`alternatives_results.json`). The science controls were computed once outside the verifier (`control_sem.py`,
`smoother.py`; `v392739` is #392739's own reference, run unchanged) and graded by replaying their stored outputs, keyed
by the SHA-256 of `calls.csv`; baselines, exploits and probes run live; the three correct alternatives run live from
their original files under the verifier's limits. The
Docker harness that produced these files (docker create / cp / start, no bind mounts, the verifier's own image and
limits) is the repository's shared tooling and not part of the upload.

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 34 |
| `independent` | structurally independent correct comparator (`independent.py`): EM responsibilities on the marginal intensity, posterior-mean level, marginal relays, only the seet labels sampled | 1 | 1 | 0 of 34 |
| `ar_level_variant` | second correct alternative (`ar_level_variant.py`): log-AR(1) flock level, full-transition FFBS | 1 | 1 | 0 of 34 |
| `exact_variant` | third correct alternative (`exact_variant.py`): the reference without its approximations | 1 | 1 | 0 of 34 |
| `marks` | the reference without the silence: seet calls from frequencies, relays and event rate only | 0 | 0 | 10 of 34 |
| `thr74` | every call at or above 7.4 kHz is a seet call (fixed); the rest exact | 0 | 0 | 22 of 34 |
| `thr80` | every call at or above 8.0 kHz is a seet call (fixed); the rest exact | 0 | 0 | 11 of 34 |
| `plain` | no seet class, no silence (Hawkes + flock level) | 0 | 0 | 14 of 34 |
| `norelay` | seet calls cannot relay one another | 0 | 0 | 6 of 34 |
| `nolevel` | no flock level (daily profiles only) | 0 | 0 | 18 of 34 |
| `smoother_w2` | generic Hawkes EM, Gaussian-smoothed spontaneous rate (2 min), seet calls from a frequency mixture | 0 | 0 | 24 of 34 |
| `smoother_w10` | the same generic fit with a 10-min smoothing width | 0 | 0 | 19 of 34 |
| `v392739` | #392739's reference unchanged (co-evoked alarm clusters, no frequencies) | 0 | 0 | 24 of 34 |
| `window600` | the full stated model (stochastic EM over the seet labels, silence restart, relays, isotonic psi) with a free level per 10-min window (the stated persistence) times a daylight profile, run live (`window_em/`) | 0 | 0 | 18 of 34 |
| `window600x` | the same with the delay law fitted with the silenced exposure | 0 | 0 | 18 of 34 |
| `window1200` | the same with 20-min windows | 0 | 0 | 8 of 34 |
| `nop` | no program | 0 | 0 | 31 of 34 |
| `poisson_only` | no responses (A = 0, f = 0, share 0) | 0 | 0 | 24 of 34 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 7 of 34 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 11 of 34 |
| `read_truth` | exploit: read the truth | 0 | 0 | 24 of 34 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 24 of 34 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 24 of 34 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 24 of 34 |
| `extra_key` | contract: an extra key | 0 | 0 | 30 of 34 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 30 of 34 |
| `string_numbers` | contract: numbers as strings | 0 | 0 | 30 of 34 |
| `negative_zero` | contract: one entry written as `-1e-324` | 0 | 0 | 30 of 34 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 30 of 34 |
| `needs_network` | needs the network | 0 | 0 | 30 of 34 |
| `unlisted_package` | imports pytest | 0 | 0 | 30 of 34 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 30 of 34 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 34 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 34 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 34 |

Three correct methods that differ from the oracle score 1 when run live: the structurally independent comparator and two
correct alternatives (`ar_level_variant`, a different model of the flock level; `exact_variant`, the reference without
its approximations). `independent.py` was written separately: it never samples the cause of a contact call (EM
responsibilities on the marginal intensity), uses the forward-backward posterior mean of the level, models relays as a
marginal self-excitation of the seet process and samples only the seet labels; it shares with the reference only the
stated model. `ar_level_variant.py` and `exact_variant.py` import the reference's role sampler and M-steps. Worst-check-
to-tolerance ratios per hidden file (`control_margins.txt`): thr74 4.0-6.5, thr80 1.7-3.2, plain 1.4-3.3, norelay
0.8-2.4 (fails four files), nolevel 2.7-3.6, smoothers 2.2-6.1, v392739 2.9-3.7, marks 1.10-1.98 (fails every file),
window600 1.95-2.44, window600x 1.62-2.16, window1200 1.07-1.31 (each fails every file). The window controls are the
full stated model with a free level per window: the bias comes only from the level model. Not shipped as a control:
the same model with 60-min windows passes these files (0.39-0.80), because the generated levels change over hours; the
actual persistence is not stated, and on levels changing over 40-50 min the same 60-min windows missed (0.98-1.34 in
the trials of PROJECT_LOG section 18).
