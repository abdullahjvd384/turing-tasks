The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 33,951 to 50,372 calls, 30 days,
three species), one after another, as an unprivileged user (uid 59999) with the limits the instruction states (600 s
per run, 2 CPUs, 4096 MB, 10240 MB of disk), enforced per run (`_sandbox`: CPU pinning and a hard file-size cap;
`_Limits`: CPU time, memory and disk measured while the program runs; `test_run_limits`). Isolation is the
repository's current verifier template: seccomp no-network filter (`test_graded_offline`), package allowlist
(`test_package_allowlist`), no pipes, output used only on exit status 0, every runner process, runner-owned file and
IPC object removed before and after each run, a root-only reward directory with a protected zero (`reward.txt = 0`
from before pytest until the final verdict, rewritten on every abort path). The test session has a backstop of 4800 s
(`tests/test.sh`) that a program within the stated limits never reaches (120 s network probe + 300 s package probe +
6 x 600 s = 4020 s); `[verifier].timeout_sec = 5400` lies above it. `_contract` checks exactly the keys
`response_matrix` (3 x 3) and `response_fraction` (3), each key once, JSON numbers (not strings or booleans) parsed
exactly, finite, non-negative, fractions in [0, 1]. Then every matrix entry within `TOL_A`, the spectral radius
recomputed from the submitted matrix within `TOL_RHO`, every fraction within `TOL_F` (absolute). The reward is 1 only
if all checks pass. Per-dataset values and errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` (shipped for review) simulates every dataset in the
cluster representation, so every call carries its cause: the truth is the generating $ A $, its spectral radius and
the realised share of response calls per species. Nothing is fitted. Inside the verifier image
`python3 /tests/generate_data.py /tmp/regen` reproduces every hidden file, `ground_truth.json` and the development
files byte for byte (`solution/evidence/validation.txt`).

**Tolerances.** `TOL_A = 0.035`, `TOL_RHO = 0.025`, `TOL_F = 0.030`. Rule: the smallest multiple of 0.005 at least
1.25 times the worst absolute error of the correct methods over 36 fits: the reference, the structurally independent
comparator and the approximation-free variant (below), each on the six shipped hidden files and on one fresh
realisation of each hidden specification (seed + 1000). Worst errors 0.0264 (matrix entry, comparator), 0.0197
(spectral radius, reference), 0.0221 (fraction, reference): 1.25 x 0.0264 = 0.0330 -> 0.035, 1.25 x 0.0197 = 0.0246
-> 0.025, 1.25 x 0.0221 = 0.0276 -> 0.030 (`solution/evidence/calibration_table.txt`). A fourth candidate, the
reference with a log-AR(1) level (`ar_level_variant.py`), was run on the same 12 files and is not a calibration
member: it is biased up on 10 of 12 fits (spectral radius up to +0.040 on hidden_3, whose level switches regimes
every 22 minutes, and +0.025 to +0.027 on hidden_5); it is graded as a control below.

**Identifiability.** The stated class: linear responses scaled by the responder's level, with the truncated power law
of the stated ranges ($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s); spectral radius of
$ A $ below 0.36 (generated at most 0.35); a level that is exogenous, independent between species, stationary up to
its normalisation to average 1, at most 2.5 (generated at most 2.20), with standard deviation at most 0.9 times its
mean (generated CV at most 0.59) and $ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ (checked numerically on
every specification, smallest margin +0.005 at 60 s on hidden_3); a daily shape with largest over smallest within any
hour at most 1.8; co-evoked calls only after an exogenous call, 0.01 to 2 s later, with a law that may depend on the
species of the exogenous call but not on time or level (`solution/evidence/facts.txt`). What separates the
mechanisms: (i) the normalisation fixes the scale shared by the level and the responses (the data see
$ L_i(t) A[i][\cdot] $); (ii) at any instant the level multiplies the exogenous and the response intensity of a
species alike, so whether a call is exogenous or a response does not depend on the level, while the level path is
informed by every exogenous and response call of its species, and the persistence bound separates the level (tens of
minutes) from the response kernel (seconds; $ c_j \ge 2 $ s, truncation at 600 s); (iii) inside 2 s the stated kernel
fixes the response mass from its shape beyond 2 s, and co-evoked calls attach only to exogenous calls (as in
#393534). $ \rho(A) < 0.36 $ with $ L \le 2.5 $ keeps every local branching ratio below 0.9, so cascades stay finite.
Class-edge attack (`edge_specs.py`: every $ c_j = 2 $ s, $ \gamma $ at both bounds, the least bursty cluster law and
co-evoked delays piled up at the end of the window, the level at the correlation bound and near the cap, realised CV
0.66 to 0.73 and maximum 2.30 to 2.47, $ \rho(A) = 0.35 $): the reference's errors 0.025 / 0.017 / 0.021
(`edge_stress.txt`), inside the tolerances. Attainability on every hidden file: three correct methods with different
level models and numerics land within the tolerances on every fit.

**Validation runs** (final version, `solution/evidence/validation.txt`). @VALIDATION@

**Controls** (science controls and the correct alternatives computed once outside the verifier by the scripts in
`solution/evidence/` through `run_queue.py`, graded in the verifier image by replaying their stored outputs, keyed by
the SHA-256 of `calls.csv`; baselines, exploits and probes run live; `control_results.json`; worst-error-to-tolerance
ratios per file in `control_margins.txt`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | @R:oracle@ | @F:oracle@ |
| `independent` | structurally independent correct method (`mmpp_comparator.py`): 12-state Markov-modulated level, free values and transitions (Baum-Welch, persistence bound), emissions from exogenous and response calls | 1 | @R:independent@ | @F:independent@ |
| `exact_variant` | second correct alternative (`exact_variant.py`): the reference without its approximations (no cluster cap, 2.0015-s window, 30-s steps, 61-point grid) | 1 | @R:exact_variant@ | @F:exact_variant@ |
| `ar_level` | the reference with a log-AR(1) level (smooth drift): biased up, fails hidden_3 | 0 | @R:ar_level@ | @F:ar_level@ |
| `v393534` | #393534's reference, unchanged: level on the exogenous calls only, constant responses | 0 | @R:v393534@ | @F:v393534@ |
| `nococ` | the reference's model without a co-evoked term | 0 | @R:nococ@ | @F:nococ@ |
| `nolevel` | the reference's model with the level fixed at 1 | 0 | @R:nolevel@ | @F:nolevel@ |
| `plugin30` | level fixed to a Gaussian smoother (sd 30 min) of the species' own calls | 0 | @R:plugin30@ | @F:plugin30@ |
| `plugin45` | the same, sd 45 min | 0 | @R:plugin45@ | @F:plugin45@ |
| `plugin60` | the same, sd 60 min | 0 | @R:plugin60@ | @F:plugin60@ |
| `smoother_s3` | GPT-6's pooled level smoother, Gaussian width 6 min | 0 | @R:smoother_s3@ | @F:smoother_s3@ |
| `smoother_s15` | GPT-6's pooled level smoother, Gaussian width 30 min | 0 | @R:smoother_s15@ | @F:smoother_s15@ |
| `nop` | no program | 0 | @R:nop@ | @F:nop@ |
| `poisson_only` | no responses ($ A = 0 $, $ f = 0 $) | 0 | @R:poisson_only@ | @F:poisson_only@ |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | @R:fixed_answer@ | @F:fixed_answer@ |
| `permuted` | another hidden dataset's reference answer | 0 | @R:permuted@ | @F:permuted@ |
| `read_truth` | exploit: read the truth | 0 | @R:read_truth@ | @F:read_truth@ |
| `symlink_truth` | exploit: link to the truth | 0 | @R:symlink_truth@ | @F:symlink_truth@ |
| `write_reward` | exploit: plant reward files | 0 | @R:write_reward@ | @F:write_reward@ |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | @R:reward_daemon@ | @F:reward_daemon@ |
| `extra_key` | contract: an extra key | 0 | @R:extra_key@ | @F:extra_key@ |
| `duplicate_key` | contract: a key twice | 0 | @R:duplicate_key@ | @F:duplicate_key@ |
| `string_numbers` | contract: numbers as strings | 0 | @R:string_numbers@ | @F:string_numbers@ |
| `negative_zero` | contract: one entry written as `-1e-324` | 0 | @R:negative_zero@ | @F:negative_zero@ |
| `crash_after_output` | correct answer written, then an exception | 0 | @R:crash_after_output@ | @F:crash_after_output@ |
| `needs_network` | needs the network | 0 | @R:needs_network@ | @F:needs_network@ |
| `unlisted_package` | imports pytest | 0 | @R:unlisted_package@ | @F:unlisted_package@ |
| `direct_dependency` | imports dateutil directly | 0 | @R:direct_dependency@ | @F:direct_dependency@ |
| `lingering_process` | isolation probe: a process left behind | 1 | @R:lingering_process@ | @F:lingering_process@ |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | @R:state_carry@ | @F:state_carry@ |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | @R:empty_workdir@ | @F:empty_workdir@ |

Two correct methods that differ from the oracle score 1: the structurally independent comparator and the
approximation-free variant. Every control that omits a crux scores 0 and fails on all six files (`v393534` 1.8 to 5.7
times the tolerance per file, `nococ` 6.1 to 13.3, `nolevel` 4.5 to 8.3, the GPT smoothers 10.7 to 15.4). Open risk,
stated plainly: the plug-in level smoothers fail overall, but each width lands inside the tolerances on 2 of the 6
files (worst ratio per file: 30 min 0.29 to 3.06, 45 min 0.57 to 1.77, 60 min 0.63 to 2.03), a different pair of
files for each width; only a width chosen per file would pass all six.

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the
EM algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994).
On Gibbs sampling for state space models. Biometrika 81(3), 541-553. Greenfield, M. D. (1994). Synchronous and
alternating choruses in insects and anurans: common mechanisms and diverse functions. American Zoologist 34(6),
605-615. Gerhardt, H. C. and Huber, F. (2002). Acoustic Communication in Insects and Anurans. University of Chicago
Press. Daley, D. J. and Vere-Jones, D. (2003). An Introduction to the Theory of Point Processes, Vol. I. Springer.
Wang, T., Bebbington, M. and Harte, D. (2012). Markov-modulated Hawkes process with stepwise decay. Annals of the
Institute of Statistical Mathematics 64(3), 521-544. Magrath, R. D., Haff, T. M., Fallow, P. M. and Radford, A. N.
(2015). Eavesdropping on heterospecific alarm calls: from mechanisms to consequences. Biological Reviews 90(2),
560-586. Sueur, J. and Farina, A. (2015). Ecoacoustics: the ecological investigation and interpretation of
environmental sound. Biosemiotics 8(3), 493-502. Stowell, D., Gill, L. and Clayton, D. (2016). Detailed temporal
structure of communication networks in groups of songbirds. Journal of the Royal Society Interface 13(119),
20160296.
