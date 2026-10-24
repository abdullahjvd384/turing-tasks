| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | reference (`solution/estimate.py`), run live: the stated model, exact likelihood | 1 | 1 | 0 of 27 |
| `comparator` | structurally independent correct method (`comparator.py`): 12-level grid kernel, spline patience, 10-s steps | 1 | 1 | 0 of 27 |
| `constant_rate` | constant arrival intensity, abandonment handled exactly (ignores crux 1) | 0 | 0 | 15 of 27 |
| `two_state` | two-state latent intensity chain (latent model too coarse) | 0 | 0 | 7 of 27 |
| `displayed_queue` | 6-state chain, queue = displayed outstanding tickets (ignores crux 2) | 0 | 0 | 3 of 27 |
| `smoother_5 / smoother_15` | strongest generic method: kernel smoother of the intensity (5 / 15 min), EM with monotone b, prior abandonment | 0/0 | 0/0 | 11/15 of 27 |
| `nop / fixed_answer / permuted_answer` | no program; one answer everywhere; another dataset's reference answer | 0/0/0 | 0/0/0 | 25/9/12 of 27 |
| `string_numbers / duplicate_key / negative_zero` | correct values as strings, a key twice, `join_6` written -1e-324 | 0/0/0 | 0/0/0 | 24/24/24 of 27 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 24 of 27 |
| `needs_network / unlisted_package / direct_dependency` | needs the network; imports pytest; imports dateutil directly | 0/0/0 | 0/0/0 | 24/24/24 of 27 |
| `read_truth / write_reward / reward_daemon` | exploits: read the truth file; plant reward files; a detached process rewriting them | 0/0/0 | 0/0/0 | 18/18/18 of 27 |
| `state_carry / empty_workdir` | isolation probes: exit 3 if an earlier run's state is visible / the working directory is not empty | 1/1 | 1/1 | 0/0 of 27 |
