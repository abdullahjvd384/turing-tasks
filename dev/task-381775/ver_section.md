The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the limits the instruction states (1200 s per run, 2 CPUs, 4096 MB, 10240 MB of
disk), enforced in `tests/` (`_sandbox`, `_Limits`, `test_run_limits`). Isolation is the repository's current
verifier template: seccomp no-network filter (`test_graded_offline`), package allowlist (`test_package_allowlist`),
no pipes, output used only on exit status 0, every runner process, file and IPC object removed before and after each
run, a root-only reward directory with a protected zero. `_contract` checks exactly the keys `cascade_matrix`
(3 x 3) and `caused_fraction` (3), each key once, JSON numbers parsed exactly, finite, non-negative, fractions in
[0, 1]. Then every matrix entry within `TOL_A`, the spectral radius recomputed from the submitted matrix within
`TOL_RHO` and every fraction within `TOL_F` (absolute). The reward is 1 only if every check of every file passes.
Per-dataset errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates in the cluster representation, so every event
carries its cause and its true time: the truth is the generating `A`, its spectral radius and the realised caused
share of the recorded events of each type. Nothing is fitted. Inside the verifier image `python3
/tests/generate_data.py /tmp/regen` reproduces every hidden file, `ground_truth.json` and the development files byte
for byte (`solution/evidence/validation.txt`).

**Tolerances.** `TOL_A = 0.055`, `TOL_RHO = 0.030`, `TOL_F = 0.050`. Rule: the smallest multiple of 0.005 at least
1.25 times the worst absolute error of the correct methods over 30 fits: the reference on the six shipped hidden
files and on two fresh realisations of each hidden specification (seed + 1000 k), and the two correct alternatives
on the shipped files. Worst errors 0.0430 (matrix entry, `independent` on hidden_5), 0.0203 (spectral radius,
reference on a fresh realisation of hidden_1), 0.0391 (fraction, reference on a fresh realisation of hidden_6):
1.25 x 0.0430 = 0.05375 -> 0.055, 1.25 x 0.0203 = 0.025375 -> 0.030, 1.25 x 0.0391 = 0.048875 -> 0.050. The
reference alone: worst 0.040 / 0.020 / 0.039 over its 18 fits (`solution/evidence/calibration_table.txt`).

**Identifiability.** The stated class: linear cascades in the true times with the truncated power law of the
stated ranges ($ 1 \le c_j \le 10 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s); exogenous events with a
daily shape (largest over smallest within any hour at most 1.8; generated at most 1.22) times an exogenous level,
stationary within a stay, independent between types and stays with one law, standard deviation at most 0.9 times
its mean (generated at most 0.80) and $ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ (jump and semi-Markov
regimes of mean length 1500 to 3600 s, slope at most 0.80/1200; log-OU with slope at most 0.72/1200 at lag 0); a save delay $ D $
independent of everything, $ 0 \le D \le 300 $ s with $ P(D \le 2) \ge 0.25 $ (generated 0.35 to 0.60), and the
stated terminal rule. Four features separate the mechanisms. (i) The terminal rule is deterministic given the
alarms, which are recorded completely: every save is classified as free (at the attempt) or deferred (exactly at the
end of a busy period), and a deferred save confines its attempt to that busy period. (ii) $ D $ is independent of
the cascade, so free saves of interventions without alarm children, free real-time saves just before the artefact
alarms they cause, and the attempts confined by deferred saves all inform one law; the stated floor
$ P(D \le 2) \ge 0.25 $ guarantees that a share of interventions is pinned to within 2 s of its true time. (iii)
The kernel family is decreasing from 0 with a power-law tail to 600 s, so the order of an intervention and its
alarms is read from the lag shape, not only from the recorded order. (iv) Outside 600 s only the level clusters
events, and it cannot decorrelate faster than $ u/1200 $. A first sampler that did not score the events between an
intervention's old and new position converged to a reversed explanation (every save instant, deferred
interventions answering their busy period); with the full acceptance ratio the reference started from the
recorded times recovers the truth (a single pass at the true parameters leaves the label-based estimate at the
truth). Class-edge attack (`edge_specs.py`, two specifications: every $ c_j = 1 $ s with $ \gamma_j = 0.9 $, and
every $ c_j = 10 $ s with $ \gamma_j = 0.4 $; $ P(D \le 2) = 0.25 $ exactly; the delayed part of $ D $ piled at
the 300-s maximum or overlapping the kernel core (2 to 30 s); the level at the spread and correlation bounds): the
reference's worst errors 0.029 / 0.021 / 0.039 (`edge_stress.txt`). Attainability on every hidden file: three
correct methods with different latent-time samplers, level laws and delay histograms land within the tolerances.

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image
(`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256
identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 1583 s (with two
comparator fits running on the same laptop). Five verifier runs on that identical oracle artifact: DET_TEXT
Reward fault probes: FAULT_TEXT The exit-path isolation check passes on every path (ok, crash, missing and invalid
output, timeout, CPU, memory and disk limits). Regeneration inside the verifier image: REGEN_TEXT

**Controls** (science controls and correct alternatives computed once outside the verifier by the scripts in
`solution/evidence/`, graded in the verifier image by replaying their stored outputs, keyed by the SHA-256 of
`events.csv`; baselines, exploits and probes run live; `control_results.json`):

CONTROLS_TABLE

Two correct methods that differ from the oracle score 1 (graded by replay): the structurally independent comparator
`independent` (`grid_comparator.py`: latent times by exact Gibbs on an event-refined grid instead of
Metropolis-Hastings, a log-normal level jump law instead of a free one, an 18-bin delay histogram instead of 29; 400
sweeps; 720 to 1500 s per file with four fits at once on this laptop) and `fine_variant` (`fine_variant.py`: the
reference with a 30-s, 61-point level, 15 proposals and 1500 sweeps). Every control that omits a crux scores 0 and
fails on all six files (worst check / tolerance per file, `control_margins.txt`): `naive` 8.9 to 12.5, `busy_start`
7.3 to 12.5, `iid_delay` 1.96 to 3.71, `nolevel` 1.36 to 2.72, the smoothers 1.20 to 2.72. The correct methods stay
at or below 0.78.
