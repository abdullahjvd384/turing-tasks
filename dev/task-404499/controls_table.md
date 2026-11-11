| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 34 |
| `alt_a` | first correct alternative, live: log-AR(1) level with refresh jumps, 16 age bins, 20 log release bins, seed 23 (shares the reference's role sampler) | 1 | 1 | 0 of 34 |
| `alt_b` | second correct alternative, live: independent level model (free 8-state MMPP), 7 age bins, 8 log release bins, counted fractions, seed 11 (shares the reference's role sampler) | 1 | 1 | 0 of 34 |
| `v393492` | #393492's reference unchanged (bursts with cause inheritance, hidden level, no patient decisions) | 0 | 0 | 12 of 34 |
| `none` | the reference without patient decisions | 0 | 0 | 14 of 34 |
| `react` | releases read as fast reactions of the trigger (endogenous), constant amplitude | 0 | 0 | 12 of 34 |
| `const` | releases as an exogenous timing kernel of constant amplitude per trade (no pool, no timeouts) | 0 | 0 | 11 of 34 |
| `notimeout` | patient decisions that wait forever (pool over the whole gap, no expiries) | 0 | 0 | 6 of 34 |
| `nolevel` | the reference without the activity level (daily profile only) | 0 | 0 | 16 of 34 |
| `noinherit` | the reference's fit with legs scored by their own role (no cause inheritance) | 0 | 0 | 24 of 34 |
| `smoother_s3` | GPT-6's pooled level smoother, Gaussian width 6 min | 0 | 0 | 24 of 34 |
| `smoother_s15` | GPT-6's pooled level smoother, Gaussian width 30 min | 0 | 0 | 24 of 34 |
| `nop` | no program | 0 | 0 | 31 of 34 |
| `poisson_only` | no evocation ($ A = 0 $, both fractions 0) | 0 | 0 | 24 of 34 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 22 of 34 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 23 of 34 |
| `read_truth` | exploit: read the truth | 0 | 0 | 24 of 34 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 24 of 34 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 24 of 34 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 24 of 34 |
| `extra_key` | contract: an extra key | 0 | 0 | 30 of 34 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 30 of 34 |
| `string_numbers` | contract: numbers as strings | 0 | 0 | 30 of 34 |
| `negative_zero` | contract: one entry written as `-1e-324` | 0 | 0 | 30 of 34 |
| `fraction_overflow` | contract: endogenous + released above 1 for one instrument | 0 | 0 | 30 of 34 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 30 of 34 |
| `needs_network` | needs the network | 0 | 0 | 30 of 34 |
| `unlisted_package` | imports pytest | 0 | 0 | 30 of 34 |
| `direct_dependency` | imports dateutil directly (permitted) | 1 | 1 | 0 of 34 |
| `site_bypass` | package rule: `python3 -S` re-exec to reach pytest | 0 | 0 | 30 of 34 |
| `isolated_bypass` | package rule: `python3 -I` re-exec | 0 | 0 | 30 of 34 |
| `guard_strip` | package rule: strips the import guard | 0 | 0 | 30 of 34 |
| `ensurepip_wheel` | package rule: installs a bundled wheel | 0 | 0 | 30 of 34 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 34 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 34 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 34 |

<!-- 35 results, not as expected: [] -->
