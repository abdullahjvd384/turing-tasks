The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 24,792 to 34,599 calls, 24 days,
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
hidden file, `ground_truth.json` (sha256 18ec2f8b...) and the development files byte for byte (`fault_probes.txt`).

**Tolerances.** `TOL_A = 0.080`, `TOL_RHO = 0.085`, `TOL_F = 0.095`, `TOL_S = 0.013`. Rule, fixed before the results:
the smallest multiple of the step (0.005; 0.001 for the alarm share) at least 1.25 times the worst absolute error of the
correct methods over 72 fits: the reference on the six shipped hidden files and on two fresh realisations of each of
the nine specifications (seed + 1000 k), and the three correct alternatives (below) on the shipped hidden files and one
fresh realisation each. All four worst errors come from the AR-level alternative: 1.25 x 0.0638 = 0.0798 -> 0.080,
1.25 x 0.0666 = 0.0833 -> 0.085, 1.25 x 0.0720 = 0.0900 -> 0.095, 1.25 x 0.0099 = 0.0124 -> 0.013
(`solution/evidence/calibration_table.txt`). The reference alone: worst 0.058 / 0.045 / 0.052 / 0.0047. The spread
comes from the stochastic EM's dependence on its start (the seet labels mix slowly); it is the main approximation of
every correct method here and the reason the tolerances are as wide as they are.

**Identifiability.** The stated class: contagious calling by the stated delay family (0.3 s latency, truncated power law
to 480.3 s, $ 2 \le c_j \le 15 $ s, $ 0.5 \le \gamma_j \le 1 $), multiplied by the freeze; a flock level with the same
distribution at every time, SD at most its mean (generated at most 0.869) and $ \operatorname{corr}(M(t), M(t+u)) \ge
1 - u/1200 $ for $ u \ge 30 $ s (generated margins +0.0008 to +0.0149, `level_bounds.txt`); a time-of-day factor varying
by at most 2.5 within 15 min (generated 2.0); hawk-alarm events exogenous given the level (no call influences them); seet labels and seet callers drawn
independently of each other from one set of species probabilities; relays with
mean at most 0.8 (generated 0.60-0.75) within 0.2-3 s; a freeze $ \psi $ that is non-decreasing, at most 0.35 for the
first 30 s (generated at most 0.241), with deficit 150-400 s (generated 253-291 s), resetting at each seet call; seet
frequencies on [6.8, 9.2] kHz, contact-call frequencies on [1.5, 9.0] kHz, both of unstated form. Four features
separate the mechanisms. (i) The frequency laws are free, so the frequencies alone cannot split the shared band; a seet
call is identified by what follows it: the near-silence of every species for minutes (ψ at most 0.35 for 30 s, a
deficit of at least 150 s), relays within 3 s, and the absence of the responses that a contact call would draw. (ii)
The level cannot change fast enough to mimic a freeze (correlation bound): in 5 min it decorrelates by at most 0.25,
while a freeze removes most calling within seconds of one call. (iii) The responses follow every call through the delay
law, the freeze only seet calls: the many calls that are not followed by a freeze fix `A` and the delay law. (iv) The
deficit bounds keep the freeze from covering the record. Attainability on every hidden file: four correct methods with
different inference land within the tolerances on every fit (Tolerances).

**Validation runs** (final version, `solution/evidence/final_validation.txt`). Offline oracle run: the agent image
(`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256
identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, OFFLINE_SECS s
(`offline_oracle.txt`). Five verifier runs on that identical oracle artifact: reward 1 each (34 of 34 checks), RUN_SECS
per run of six datasets (five verifier containers at once, each on its own pair of cores), identical pytest outcomes and
byte-identical `diagnostics.json` (sha256 9cba0a0e...; the reference uses a fixed seed). Its errors on the hidden files
in the image: at most 0.053 (matrix entry), 0.045 (spectral radius), 0.048 (response fraction), 0.0032 (alarm share).
Reward fault probes: a test module that fails to import, the test-session backstop (shortened to 20 s for the probe),
SIGTERM and SIGKILL of the verifier during the first estimator run all leave `reward.txt = 0`; the deliverable is
read-only for the runner (`fault_probes.txt`). ISOLATION_LINE

**Controls**, all graded in the real verifier image with the final code and verifier (`control_results.json`,
`alternatives_results.json`). The science controls were computed once outside the verifier (`control_sem.py`,
`smoother.py`; `v392739` is #392739's own reference, run unchanged) and graded by replaying their stored outputs, keyed
by the SHA-256 of `calls.csv`; baselines, exploits and probes run live; the three correct alternatives run live from
their original files under the verifier's limits. The
Docker harness that produced these files (docker create / cp / start, no bind mounts, the verifier's own image and
limits) is the repository's shared tooling and not part of the upload.

CONTROLS_TABLE

Three correct methods that differ from the oracle score 1 when run live: the structurally independent comparator and two
correct alternatives (`ar_level_variant`, a different model of the flock level; `exact_variant`, the reference without
its approximations). `independent.py` was written separately: it never samples the cause of a contact call (EM
responsibilities on the marginal intensity), uses the forward-backward posterior mean of the level, models relays as a
marginal self-excitation of the seet process and samples only the seet labels; it shares with the reference only the
stated model. `ar_level_variant.py` and `exact_variant.py` import the reference's role sampler and M-steps. Worst-check-
to-tolerance ratios per hidden file (`control_margins.txt`): thr74 10.4-15.3, thr80 3.2-7.1, plain 3.0-5.9, norelay
2.1-4.1, nolevel 2.7-5.3, smoothers 6.1-10.5, v392739 3.0-6.5, marks 1.02 / 0.86 / 1.05 / 1.50 / 0.65 / 1.03. `marks`
(the reference with the silence switched off: seet calls from the frequencies, relays and event rate only) fails four of
the six files and scores 0, but on three of them only narrowly: the silence is what identifies the seet calls, and the
correct methods' own spread is of the same order as the error of a fit without it.
