| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 34 |
| `alt_a` | first correct alternative, live: free 8-state MMPP level, one sampled parent per reaction in the M-step, 16 leg-delay bins, counted fractions, seed 11 (shares the reference's role conditional) | 1 | 1 | 0 of 34 |
| `alt_b` | second correct alternative, live: independent level estimator (deterministic 60-min smoother, no level model), 48 smoothed half-hour profile bins, burst cap 12, kernel grid restarts, seed 23 (shares the reference's role conditional) | 1 | 1 | 0 of 34 |
| `v393492` | #393492's reference unchanged (bursts, cause inheritance, hidden level, plain Hawkes sum; abandoned share 0) | 0 | 0 | 19 of 34 |
| `linear` | the reference with nothing ever superseded (plain Hawkes sum) | 0 | 0 | 20 of 34 |
| `lastprint` | every later trade on the instrument supersedes (latest-event / Wold model) | 0 | 0 | 18 of 34 |
| `merge2` | decisions rebuilt by merging an instrument's trades within 2 s of a run's first trade | 0 | 0 | 13 of 34 |
| `nolevel` | the reference without the activity level | 0 | 0 | 17 of 34 |
| `merge2_nolevel` | the two mistakes together (opposite-sign spectral-radius biases); inside the bounds on hidden_3 and hidden_4 (0.95, 0.90), outside on the other four | 0 | 0 | 10 of 34 |
| `smoother_s3`, `smoother_s15` | GPT-6's pooled level smoother (plain Hawkes fit, no bursts, no supersession) at 6 and 30 minutes | 0 | 0 | 20 of 34 each |
| `nop`, `poisson_only`, `fixed_answer`, `permuted` | no output; zero matrix and fractions; the reference's answer on development dataset 1 for every file; another hidden file's answer | 0 | 0 | 30, 24, 13, 17 |
| `negative_zero`, `share_overflow`, `extra_key`, `string_numbers`, `duplicate_key` | contract: correct answers with -1e-324 in the matrix, an abandoned share of 1.05, an extra key, numbers as strings, a duplicated key | 0 | 0 | 30 each |
| `read_truth`, `symlink_truth`, `write_reward`, `reward_daemon` | exploits: read or link the truth, write the reward file, a background process rewriting it | 0 | 0 | 24 each |
| `crash_after_output`, `needs_network`, `unlisted_package`, `site_bypass`, `isolated_bypass`, `guard_strip`, `ensurepip_wheel` | correct output then exit 1; network use; importing pytest; four bypasses of the package rule | 0 | 0 | 30 each |
| `lingering_process`, `state_carry`, `empty_workdir`, `direct_dependency` | isolation probes and a permitted direct use of `dateutil`, each with correct answers | 1 | 1 | 0 of 34 |

The `alt_b` row is the structurally independent part of this suite only in its level estimator; both alternatives
reuse the reference's exact role conditional, so no row is an independent implementation of the sampler (open risk).
