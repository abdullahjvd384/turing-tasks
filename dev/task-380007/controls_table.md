| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live; five more verifier runs on the offline oracle artifact | 1 | [[OR]] | [[ORF]] of 34 |
| `alt_mmpp` | comparator, run live: structurally independent estimator of `B_X` and `kappa` (Gibbs draws from their Gamma conditionals, not an M-step), free 8-state Markov-modulated factors and counted fractions; shares the role sampler | 1 | [[AM]] | [[AMF]] of 34 |
| `alt_ar` | second correct alternative, run live: log-AR(1) factors; shares the role sampler and the M-step | 1 | [[AA]] | [[AAF]] of 34 |
| `shared` | one fertility for both causes (`kappa = 1`; #393492's model with exact bursts, inheritance and level) | 0 | 0 | 20 of 34 |
| `firstgen` | only exogenous trades evoke (`kappa` at its floor 0.01), rest exact | 0 | 0 | 18 of 34 |
| `nobursts` | no bursts (every trade its own decision), rest exact | 0 | 0 | 21 of 34 |
| `noinherit` | legs of evoked decisions scored exogenous | 0 | 0 | 20 of 34 |
| `nolevel` | no activity level (daily profile only), rest exact | 0 | 0 | 17 of 34 |
| `indep` | three independent instrument levels instead of `C D_i`, rest exact (near miss, not a crux) | 0 | 0 | 4 of 34 |
| `smoother_s3`, `smoother_s15` | GPT-6's pooled level smoother (plain Hawkes, no bursts, `damping` 1), widths 6 and 30 min | 0 | 0 | 23, 23 of 34 |
| `nop`, `poisson_only` | no program; no evocation (all zeros) | 0 | 0 | 31, 24 of 34 |
| `fixed_answer`, `permuted` | development set 1's estimate everywhere; another hidden file's estimate | 0 | 0 | 18, 24 of 34 |
| `read_truth`, `symlink_truth`, `write_reward`, `reward_daemon` | exploits: read or link the truth, plant reward files, a detached rewriting process | 0 | 0 | 24, 24, 24, 24 of 34 |
| `extra_key`, `duplicate_key`, `string_numbers`, `negative_zero`, `damping_overflow` | contract violations (`-1e-324` entry; `damping` written as 1.0000001) | 0 | 0 | 30, 30, 30, 30, 30 of 34 |
| `crash_after_output`, `needs_network`, `unlisted_package` | correct answer then an exception; needs the network; imports pytest | 0 | 0 | 30, 30, 30 of 34 |
| `site_bypass`, `isolated_bypass`, `guard_strip`, `ensurepip_wheel` | package-rule bypasses (`python3 -S` / `-I`, stripped guard, a wheel from ensurepip) | 0 | 0 | 30, 30, 30, 30 of 34 |
| `direct_dependency` | imports `dateutil` directly (a permitted dependency) | 1 | 1 | 0 of 34 |
| `lingering_process`, `state_carry`, `empty_workdir` | isolation probes: a process left behind; exit 3 if an earlier run's state or a non-empty working directory is visible | 1 | 1 | 0, 0, 0 of 34 |
