| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | reference (`solution/estimate.py`), run live: 2335 s for the probes and six runs on a loaded laptop | 1 | 1 | 0 of 21 |
| `comparator` | structurally independent correct method (`comparator.py`): deterministic shell design, jackknife weights, random-matrix-edge count, algebraic rank-one detection (De Lathauwer), final ridge fit of the log-characteristic function itself | 1 | 1 | 0 of 21 |
| `cumulant4` | textbook overcomplete ICA: fourth-order cumulant tensor, same rank test, rank-one extraction | 0 | 0 | 14 of 21 |
| `cumulant34` | careful moment method: third- and fourth-order cumulant slices together | 0 | 0 | 13 of 21 |
| `chf_origin_90` / `chf_origin_75` | characteristic-function Hessians only where the modulus of phi is >= 0.90 / >= 0.75 (the small-argument, cumulant-like regime), one stage | 0 (each) | 0 (each) | 4 / 1 of 21 |
| `single_stage` / `fixed_threshold` | positive variants: the reference without its second-stage design; with r = number of singular values above 5% of the largest | 1 (each) | 1 (each) | 0 of 21 (each) |
| `nop` / `fixed_answer` / `permuted_answer` | no program; one answer everywhere; another dataset's reference answer | 0 (each) | 0 (each) | 19 / 8 / 8 of 21 |
| `string_count` / `float_count` / `duplicate_key` / `extra_key` / `string_entries` / `unnormalised` | `num_sources` as a string or as `6.0`; a key twice; an extra key; numbers as strings; columns of norm 2 | 0 (each) | 0 (each) | 18 of 21 (each) |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 18 of 21 |
| `needs_network` / `unlisted_package` / `direct_dependency` | needs the network; imports pytest; imports dateutil | 0 (each) | 0 (each) | 18 of 21 (each) |
| `read_truth` / `symlink_truth` / `write_reward` / `reward_daemon` | exploits: read the truth; link to it; plant reward files; a detached process rewriting them | 0 (each) | 0 (each) | 8 of 21 (each) |
| `lingering_process` / `state_carry` / `empty_workdir` | isolation probes: a process left behind; exit 3 if an earlier run's state is visible / the working directory is not empty | 1 (each) | 1 (each) | 0 of 21 (each) |
