# ticket-queue-lost-demand-latent-arrivals

Estimate, from the ticket log and staffing roster of a multi-counter service centre, the share of arriving customers
who walked away without a ticket (never recorded) and the joining probabilities $ b(2) $, $ b(6) $ as a function of
the number of customers physically waiting, when the arrival intensity is a latent process of unspecified form and
ticket holders who lose patience stay on the books until their number is called. The deliverable is a program,
graded on six hidden datasets.

## Difficulty

Lost demand from balking and reneging is a standard question in service operations (the queue-inference literature
from Larson's queue inference engine to structural estimates of customers' delay sensitivity from call-centre and
retail queue data). Here the program sees only tickets: who took one and when, when it was called, whether the
holder was still there. Three mechanisms bias the natural methods by construction:

- **Latent demand with selection.** Queues are long when demand is high, so the ticket rate at long queues mixes the
  fall in joining with the rise in demand. A constant intensity, time blocks or a kernel smoother of the intensity
  (the strongest generic method we could write) mistake one for the other; so does a latent chain with too few
  states. The free-counter rule ($ b = 1 $ when a counter is free), the exogeneity of $ \lambda $ and a roster that
  varies independently of demand are what identify it, and only through the joint dynamics.
- **Unrecorded abandonment.** Customers react to the people physically present. A no-show's departure time is never
  recorded, so the controlling queue length is latent whenever a pending holder may already have gone, and the
  displayed count of outstanding tickets over-counts it.
- **Coupling.** The exact likelihood needs, at every moment, the joint posterior of the demand level and of which
  pending no-shows have already left (their departures drawn from the patience law conditioned on leaving before
  the call), with the patience law itself estimated from current-status data.

An agent's simulator encodes its own guess about $ \lambda $; a smoother validated on slow, smooth simulated demand
passes its own check and fails on the hidden forms (regimes, calm/wave alternation, semi-Markov holding times, a slow
times a fast factor, a birth-death walk, short spikes). An operations-research statistician would need two to three
days to specify, implement and validate the exact likelihood.

## Reference solution

`solution/estimate.py`, two stages. (i) Patience law: nonparametric maximum likelihood from current-status data
(no-show iff patience < wait), by isotonic regression. (ii) Arrival intensity: a 6-state Markov chain on 15-second
steps (free levels, free transition matrix, free initial law per day); $ b $ non-increasing (monotone
parametrisation). The latent state of a step is (intensity state, subset of pending no-shows already gone); the
subset is enumerated exactly (calls are in ticket order, so pending no-shows leave the set at its low end). The
likelihood of the ticket-taking process given the recorded queue is computed by a scaled forward-backward recursion
(Numba) and maximised by L-BFGS with the exact gradient (posterior expectations from the same pass), from two starts
in two threads. `lost_share` is the posterior expected number of walk-aways over (that + tickets). Run times on the
hidden datasets: `solution/evidence/runs.txt`.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only in the verifier image; 45-60 days,
25,000-38,000 tickets each), in place, as an unprivileged user (fixed uid 59999), with an empty private working
directory and Numba cache, inputs in a separate read-only directory, 1200 s per run, 2 CPUs, 4096 MB and 10240 MB of
disk (`[verifier.environment]`, stated in the instruction). Isolation is the repository's current verifier: a seccomp
no-network filter on every launched program (`test_graded_offline`), a package allowlist (`test_package_allowlist`),
no pipes, output used only on exit status 0, every runner process killed and every runner-owned file and IPC object
deleted before and after each run, and a root-only reward directory while submitted code can run.

For every dataset `_contract` checks exactly the keys `lost_share`, `join_2`, `join_6` (each once), JSON numbers (not
strings or booleans, parsed exactly as `decimal.Decimal`), finite, in $ [0, 1] $ as written, and
`join_6 <= join_2`. Then `|lost_share - truth| <= 0.04` and `|join - truth| <= 0.10` for both joining
probabilities. The reward is 1 only if all 27 checks pass.

**Source of the expected values.** `tests/generate_data.py` (seeded, shipped) writes every dataset and
`tests/data/ground_truth.json`: `lost_share` is the realised count of the simulation, `join_n` is $ b(n) $ of the
generating function. Nothing is fitted. Re-running it inside the verifier image reproduces every hidden file and
the truth byte for byte (`solution/evidence/image_checks.txt`).

**Tolerances.** One rule gives both constants: the smallest multiple of 0.01 that is at least 1.2 times the largest
absolute error of the two correct methods (the reference and the structurally independent comparator) over the six
hidden datasets. `lost_share`: 1.2 x 0.03292 (comparator, hidden_5) = 0.03950 -> 0.04 (`TOL_LOST`); joining
probabilities: 1.2 x 0.08263 (comparator, `join_6`, hidden_4) = 0.09916 -> 0.10 (`TOL_JOIN`). In the live verifier
run the reference's worst errors are 0.021 and 0.043 (`runs.txt`). Records: `solution/evidence/calibration_runs.jsonl`, `calibration_table.txt`.

**Identifiability.** The ticket rate during congestion is $ \lambda \, b(N) $, so a higher demand and a lower
joining probability fit the same counts; what separates them is stated in the instruction and holds in every
dataset: a customer who finds a free counter always takes a ticket ($ b = 1 $ there), $ \lambda $ is exogenous
(not influenced by the queue, the roster or decisions), each of its values lasts at least 2 minutes and lies in
$ [0.1, 3] $ (the generator asserts both), and the roster changes staffing every two hours independently of demand,
so the law of $ \lambda $ is seen directly while counters are free and carried through congested periods by its
persistence. $ b $ is non-increasing and at least 0.02 (generated floors 0.03). The patience law is identified on
the range of observed waits by the no-show indicator (current-status data), which is all the departure-time
posterior of a no-show needs. Only $ b(2) $ and $ b(6) $ are scored: every hidden dataset has between 1,830 and 2,655
tickets taken with two tickets displayed as waiting and between 64 and 1,593 with six (`solution/evidence/facts.txt`).
Evidence that the stated class pins the scored values at the stated sample sizes: two correct methods of different
model classes (a free 6-state chain on 15-s steps with the isotonic patience NPMLE; a fixed 12-level grid with a
reversible redraw/neighbour kernel on 10-s steps with a spline patience MLE) are within 0.033 and 0.083 of the truth
on every hidden dataset, and the tolerances are 1.2 times those errors.

**Controls** (science controls computed once outside the verifier by `solution/evidence/controls.py` and graded in
the verifier image by replaying their stored estimates; the reference and the probes run live;
`solution/evidence/control_results.json`):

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

Not run: trials (author's decision: no blind or model trials). Not run (time, author's decision of 2026-10-24): local
Harbor runs, fresh-seed calibration replicates, profile-likelihood scans of the scored quantities.
