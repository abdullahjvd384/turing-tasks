| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `independent` | correct alternative, **run live** from its original file (`comparator.py`, 500 sweeps, 540-s guard). Independent of the reference in the two parts that carry the crux: a continuous urgency per call (zero-or-positive choice, then random-walk Metropolis on ln nu) instead of a grid draw, an urgency law with an atom at 0 and a 32-bin density of ln nu re-estimated from the sampled values instead of a grid EM step, and coordinate ascent for (c, gamma) then a one-dimensional search for beta instead of one joint fit. Shares the stated model, the cause sweep and burst model, the hourly rates and the reply-count step (imported from `estimate.py`) | 1 | 1 | 0 of 34 |
| `exact_variant` | second correct alternative, **run live** from its original file (`exact_variant.py`). **Not independent:** the reference with a finer urgency grid (64 points on [0.03, 12]), the delay refit every sweep with 25 iterations, bursts up to 15 and another seed; it checks those approximations, not the derivation | 1 | 1 | 0 of 34 |
| `beta0` | crux omitted: the reference with beta held at 0 (delays independent of urgency) | 0 | 0 | 9 of 34 |
| `nocm` | the reference without co-evoked calls | 0 | 0 | 8 of 34 |
| `beta_mid` | the reference's matrix and variance with `latency_exponent` = 0.5, the middle of the range | 0 | 0 | 3 of 34 |
| `smoother_w2` | GPT-6's pooled smoother (the family's shared baseline), Gaussian width 4 min (2 bins of 120 s); beta reported as 0 | 0 | 0 | 16 of 34 |
| `smoother_w8` | the same smoother, width 16 min | 0 | 0 | 19 of 34 |
| `nop` | no program | 0 | 0 | 31 of 34 |
| `poisson_only` | no replies ($ A = 0 $, variance 0, beta 0) | 0 | 0 | 22 of 34 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 15 of 34 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 17 of 34 |
| `read_truth` | exploit: read the truth | 0 | 0 | 22 of 34 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 22 of 34 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 22 of 34 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 22 of 34 |
| `extra_key` | contract: an extra key | 0 | 0 | 30 of 34 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 30 of 34 |
| `string_numbers` | contract: correct values as strings | 0 | 0 | 30 of 34 |
| `negative_zero` | contract: one entry written as `-1e-324` | 0 | 0 | 30 of 34 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 30 of 34 |
| `needs_network` | needs the network | 0 | 0 | 30 of 34 |
| `unlisted_package` | imports pytest | 0 | 0 | 30 of 34 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 30 of 34 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 34 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 34 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 34 |

MISMATCH: none
