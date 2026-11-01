| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | ORACLE_REWARD | ORACLE_FAILED |
| `independent` | comparator (`mmpp_comparator.py`): 12-state Markov-modulated level by Baum-Welch, reflexivity from the next-generation matrix counted on the sampled cascades, 800 sweeps | 1 | 1 | 0 of 28 |
| `ar_level` | second correct alternative (`ar_level_variant.py`): log-AR(1) level, full-grid FFBS | 1 | 1 | 0 of 28 |
| `exact_variant` | third correct alternative (`exact_variant.py`): the reference without its approximations | 1 | 1 | 0 of 28 |
| `rho_trade` | the reference's own fit, reflexivity read as #393492's: spectral radius of the trade-weighted 3 x 3 trade-level matrix | 0 | 0 | 6 of 28 |
| `v393492` | #393492's reference unchanged: one burst probability for every decision, reflexivity = spectral radius of its trade-level matrix | 0 | 0 | 9 of 28 |
| `shared` | the reference's model and 6 x 6 identity with one burst probability (burst propensity not inherited) | 0 | 0 | 10 of 28 |
| `plain` | Hawkes + hidden level, no bursts (every fast pair an evocation) | 0 | 0 | 13 of 28 |
| `noinherit` | #393492's exact bursts, burst trades scored exogenous (no cause inheritance) | 0 | 0 | 15 of 28 |
| `aggregate2` | trades within 2 s merged into one decision (Filimonov-Sornette), Hawkes + level, R from (I + M) B | 0 | 0 | 15 of 28 |
| `nolevel` | no activity level (daily profile only), rest exact | 0 | 0 | 13 of 28 |
| `hourblocks` | free level per clock hour, rest exact | 0 | 0 | 15 of 28 |
| `smoother_s3` | GPT-6's pooled level smoother, Gaussian width 6 min | 0 | 0 | 13 of 28 |
| `smoother_s15` | GPT-6's pooled level smoother, Gaussian width 30 min | 0 | 0 | 14 of 28 |
| `nop` | no program | 0 | 0 | 25 of 28 |
| `poisson_only` | no evocation ($ B = 0 $, $ R = 0 $, $ f = 0 $) | 0 | 0 | 18 of 28 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 15 of 28 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 17 of 28 |
| `read_truth` | exploit: read the truth | 0 | 0 | 18 of 28 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 18 of 28 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 18 of 28 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 18 of 28 |
| `extra_key` | contract: an extra key | 0 | 0 | 24 of 28 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 24 of 28 |
| `string_numbers` | contract: numbers as strings | 0 | 0 | 24 of 28 |
| `negative_zero` | contract: one entry written as `-1e-324` | 0 | 0 | 24 of 28 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 24 of 28 |
| `needs_network` | needs the network | 0 | 0 | 24 of 28 |
| `unlisted_package` | imports pytest | 0 | 0 | 24 of 28 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 24 of 28 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 28 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 28 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 28 |
