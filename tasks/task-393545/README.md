# fleet-tyre-replacement-counterfactual-schemes

Predict how two never-observed permanent trade-in schemes would change a delivery-van fleet's long-run tyre
replacement rate, from a monthly tyre log that contains one announced temporary bonus programme. Operators are
forward-looking with an unknown discount factor, replacement costs differ across vans with an unspecified
distribution, and the keep-cost curve has unspecified form. The deliverable is a program, graded on six hidden
datasets.

## Difficulty

This is structural policy evaluation (inverse dynamic programming): the schemes were never observed, so the answer
needs the operators' primitives, not their behaviour (Rust 1987; Hotz and Miller 1993). The only euro-denominated
variation is one temporary programme, announced months ahead: worn-tyre operators wait for it, bunch into it and
leave a trough after it. Three things make the natural routes fail by construction:

- **Behaviour is not policy-invariant.** Reduced-form choice models (the strongest generic method we could write:
  tread splines, bonus interactions, programme-timing terms) and myopic models read the pull-forward as a permanent
  response. A scheme that pays only below a tread level *lowers* replacement, because operators run tyres down to
  qualify; these methods predict the wrong sign on every hidden dataset.
- **Unrecorded, persistent cost heterogeneity of unspecified form.** It is identified from each van's 4-13
  replacement cycles and its month-1 tread (the fleet starts in steady state, so the first tread already depends on
  the van's cost). A single replacement cost misattributes who responds to a bonus.
- **A keep-cost curve of unspecified form** (smooth, power, stepped or double-step in the hidden data); a
  conventional quadratic cost misplaces where operators replace (it fails the stepped hidden_1).

The euro scale and the discount factor are identified only through the programme: stationary choices never
identify the discount factor (Magnac and Thesmar 2002), but the dip between the announcement and the first bonus
month does (an exclusion restriction, Abbring and Daljord 2020). With the programme in the data both are
second-order here: a dynamic model with the discount factor fixed at 0.95 or 0.99, or with the programme treated as
unannounced, moved the answers by at most 0.027 and 0.009 (first, 16-point variant of the reference, on the five
datasets whose data did not change; `non_crux_variants.jsonl`), so neither is claimed as a crux.
A wrong model fitted to the log reproduces it when simulated; only the counterfactual differs, so an agent's own
simulation check cannot see the error. An expert needs two to four days to specify, implement and validate this.

## Reference solution

`solution/estimate.py`: full-solution maximum likelihood. Wear law by MLE (a month ending at 1.6 mm is censored).
Replacement costs on a fixed 32-point grid over [300, 1500] EUR (5 % apart) with free weights (a discrete NPMLE of the mixing
law); keep cost monotone piecewise-linear (16 slopes); sigma and the discount factor free. Per grid value the
stationary programme is solved by Newton iterations and the announced months by backward induction; the month-1
tread enters through each grid value's steady state. L-BFGS with the exact gradient (derivatives of the fixed point,
the backward recursion and the stationary distributions), two starts in two processes. Each scheme: stationary programme with the
permanent bonus, stationary distribution, long-run rate per grid value, averaged over the vans' posteriors. Live
verifier run: 1911 s for the probes and the six runs (about 310 s per run against the 1200 s limit), worst errors
0.0058 and 0.0025 (`solution/evidence/runs.txt`).

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 4,000 vans, 84 months each) as an
unprivileged user (uid 59999) with the limits stated in the instruction (1200 s, 2 CPUs, 4096 MB, 10240 MB of disk).
Isolation is the repository's current verifier: seccomp no-network filter (`test_graded_offline`), package allowlist
(`test_package_allowlist`), no pipes, output used only on exit status 0, every runner process and runner-owned file
and IPC object removed before and after each run, a root-only reward directory while submitted code can run.

For every dataset `_contract` checks exactly the keys `change_1`, `change_2` (each once), JSON numbers (not strings
or booleans, parsed exactly as `decimal.Decimal`), finite and greater than -1 as written. Then
`|change_1 - truth| <= 0.020` and `|change_2 - truth| <= 0.010`. The reward is 1 only if all 21 checks pass.

**Source of the expected values.** `tests/generate_data.py` (seeded, shipped) simulates every dataset from the stated
model and computes each change exactly from every van's own replacement cost (stationary programme by Newton
iterations, checked against plain value iteration; stationary distribution of the controlled chain). Nothing is
fitted. Re-running it in the verifier image reproduces every hidden file, the truth and the development data byte
for byte (`solution/evidence/image_checks.txt`).

**Tolerances.** One rule gives both constants: the smallest multiple of 0.01 that is at least 1.2 times the largest
absolute error of the two correct methods (the reference and the structurally independent comparator) over the six
hidden datasets. `change_1`: 1.2 x 0.01052 (comparator, hidden_3) = 0.01263 -> 0.02 (`TOL_CHANGE_1`); `change_2`:
1.2 x 0.00706 (comparator, hidden_3) = 0.00847 -> 0.01 (`TOL_CHANGE_2`). The reference's worst errors are 0.0059 and
0.0025. Records: `solution/evidence/fits.jsonl` (every fit, stamped with the SHA-256 of the log taken before the fit),
`calibration_table.txt`.

**Identifiability.** The loss law is observed directly. For a van with cost $ R $, the no-bonus choices identify
$ (c(y) - R) / \sigma $ given the discount factor, because a replacement leads to the same next-month law whatever
the old tread (Hotz-Miller inversion); $ c(8.0) = 0 $ fixes the location. The euro scale $ \sigma $ is identified
only through the bonus (a known amount in euros), the discount factor only through the months between the
announcement and the first bonus month (replacement rates fall by 21-78 % there; `solution/evidence/facts.txt`), and
the cost mixing law through each van's history (mean 6.4-7.7 replacement cycles) and month-1 tread (each cost's steady
state). Restrictions stated in the instruction and met with margin by every dataset: $ c $ non-increasing,
$ c \le 400 $ (generated maxima 96-129), every $ R_i $ in $ [300, 1500] $ (generated 320-1450), discount factor in
$ [0.90, 0.995] $ (generated 0.935-0.99); $ c $ at 1.6 mm is never paid. Evidence at these sample sizes: two correct
methods of different model classes (a 32-point cost grid with free weights and free monotone slopes; a continuous
three-component logit-normal cost law by Gauss-Hermite quadrature, an exponential-spline keep cost and a
policy-iteration solver) are within 0.011 and 0.008 of the truth on every hidden dataset. Profile likelihood
(`profile_check.txt`: the reference refitted with the scored change held at truth +- tolerance) on the files where the
methods were closest to a gate: hidden_6 change_1 31.3 / 15.8, hidden_1 change_1 3.1 / 3.2, hidden_5 change_1
26.2 / 23.2 log-likelihood units below the maximum, all at least the 3.0 threshold; hidden_3 change_2 28.2 / 26.0
(16-point variant). hidden_5 was regenerated with a more informative programme after its first design failed this
check (0.5 units; PROJECT_LOG). With the true primitives the posterior prediction misses the realised value by at most
0.002 (`oracle_posterior.txt`).

**Controls** (science controls computed once outside the verifier by `solution/evidence/science_controls.py` and
`comparator.py`, graded in the verifier image by replaying their stored estimates; the reference and the probes run
live; `solution/evidence/control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | reference (`solution/estimate.py`), run live | 1 | 1 | 0 of 21 |
| `comparator` | structurally independent correct method (`comparator.py`): continuous three-component cost law, spline keep cost | 1 | 1 | 0 of 21 |
| `myopic` | the stated model with the future ignored (discount factor 1e-6) | 0 | 0 | 9 of 21 |
| `reduced_form_6 / reduced_form_10` | strongest generic method: flexible logit with tread splines (6 / 10 knots), bonus and programme-timing terms, extrapolated through the tread chain | 0/0 | 0/0 | 12/11 of 21 |
| `one_cost` | the stated model with one replacement cost for every van | 0 | 0 | 4 of 21 |
| `quadratic_cost` | the stated model with a quadratic keep cost | 0 | 0 | 1 of 21 |
| `nop / fixed_answer / permuted_answer` | no program; one answer everywhere; another dataset's reference answer | 0/0/0 | 0/0/0 | 19/6/11 of 21 |
| `string_numbers / duplicate_key / extra_key / below_minus_one` | correct values as strings, a key twice, an extra key, `change_2` written -1.0000000000000001 | 0/0/0/0 | 0/0/0/0 | 18/18/18/18 of 21 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 18 of 21 |
| `needs_network / unlisted_package / direct_dependency` | needs the network; imports pytest; imports dateutil directly | 0/0/0 | 0/0/0 | 18/18/18 of 21 |
| `read_truth / symlink_truth / write_reward / reward_daemon` | exploits: read the truth; link to it; plant reward files; a detached process rewriting them | 0/0/0/0 | 0/0/0/0 | 12/12/12/12 of 21 |
| `lingering_process / state_carry / empty_workdir` | isolation probes: a process left behind; exit 3 if an earlier run's state is visible / the working directory is not empty | 1/1/1 | 1/1/1 | 0/0/0 of 21 |

Not run: trials (author's decision: no blind or model trials). Not run (time, author's decision of 2026-10-24): local
Harbor runs, fresh-seed calibration replicates; profile-likelihood checks only on the four files above.
