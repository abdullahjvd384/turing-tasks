The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the stated limits (600 s per run, 2 CPUs, 4096 MB, 10240 MB of disk), enforced in
`tests/` (`_sandbox`, `_Limits` with the exact CPU-affinity rule, `test_run_limits`). Isolation is the repository's
current verifier (`dev/shared/verifier_template/`): seccomp no-network filter (`test_graded_offline`), the package rule
enforced by the kernel (non-permitted distributions moved to a root-only directory at image build,
`tests/isolate_packages.py`) plus the import guard (`test_package_allowlist`), output used only on exit status 0 and
inside the time limit, every runner process, file and IPC object removed before and after each run, a root-only
reward directory with a protected zero and atomic reward publication. `_contract` checks exactly the keys
`branching_matrix` (3 x 3), `endogenous_fraction` and `abandoned_share` (3 each), each key once, JSON numbers parsed
exactly, finite, non-negative, fractions and shares in [0, 1]. Then every matrix entry within `TOL_A`, the spectral
radius recomputed from the submitted matrix within `TOL_RHO`, every endogenous fraction within `TOL_F` and every
abandoned share within `TOL_Q` (absolute): five test records per dataset (one CTRF record per check, 34 in all).
Reward 1 only if every check of every file passes; per-dataset errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates the decision representation event by event,
so every trade carries its decision, role, cause and the end of its liveness: `A = (I + M) B` from the generating
parameters, its spectral radius, and the realised endogenous and abandoned shares per instrument. Nothing is fitted.
Inside the verifier image `python3 /tests/generate_data.py /tmp/regen` reproduces every hidden and development file
and `ground_truth.json` byte for byte.

**Tolerances.** `TOL_A = 0.085`, `TOL_RHO = 0.065`, `TOL_F = 0.045`, `TOL_Q = 0.070`. Rule: the smallest multiple of
0.005 at least 1.25 times the worst absolute error of the correct methods over 54 fits: the reference on the six
shipped hidden files, three fresh realisations of each hidden specification (seed + 1000 k) and three realisations of
each of two class-edge specifications (Identifiability), and the two correct alternatives on the shipped files and
one fresh realisation each. Worst errors 0.0666 (matrix entry, reference, hidden_2 k = 2), 0.0507 (spectral radius,
the same fit), 0.0337 (endogenous fraction, alt_b, hidden_5 k = 1), 0.0523 (abandoned share, alt_b, hidden_4 k = 1):
1.25 x 0.0666 = 0.0832 -> 0.085, 1.25 x 0.0507 = 0.0634 -> 0.065, 1.25 x 0.0337 = 0.0421 -> 0.045,
1.25 x 0.0523 = 0.0653 -> 0.070 (`solution/evidence/calibration_table.txt`). The bounds are wider than #393492's
because `A` is the reaction strength of a trade that stays live, an extrapolation of each delay law beyond the times
the trades actually stay live (30-37 % of the potential reactions are abandoned); the hidden_2 specification (the
slowest delay laws, the smallest file) sets them. On the shipped hidden files the reference uses at most 0.50 of any
bound (laptop fits).

**Identifiability.** The stated class: linear evocation by every live trade with one shifted truncated power law per
parent instrument ($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, 0.05-600.05 s); liveness until 0.05 s after
the first later trade of a different decision on the trade's instrument; exogenous decisions arising as a Cox process
with a daily shape (largest over smallest at most 1.8 within any hour; generated at most 1.216) times an exogenous
level of unstated form (log-normal at every time, standard deviation at most 0.9 times the mean, generated at most
0.795; $ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ for $ u \ge 30 $ s); bursts of 1 to 12 legs after any
primary trade, one count law for both kinds under which a decision is a burst with probability at most 0.5 (generated
0.20-0.33), own instrument with probability at least 0.6; spectral radius below 0.75 (generated 0.586-0.700). What
identifies the crux: given the decision partition the liveness ends are observed, so each trade's exposure
`G_j(e - t)` is known and `B` follows from reactions over exposures, with the stated parametric delay law carrying the
extrapolation beyond the liveness ends (with the true partition and parents on four bench files the matrix is
recovered within 0.004-0.019 and the abandoned share within 0.015). The partition itself is identified as in #393492
(legs only after primary trades and never after legs; outside 2 s only reactions and the level cluster trades; the
stated kernel family fixes the reaction mass inside 2 s), plus one new signature: a same-instrument follower that is
a new decision cuts its predecessors' reactions, a leg does not, so the reaction rate after the follower differs
between the two readings (plot section 3 of `synthetic_plots.txt`: the surviving share of potential reactions falls
from 0.97 within 0.5 s to 0.15-0.17 at 300-600 s). Class-edge attack (`solution/evidence/edge_specs.py`, three
realisations each): edge_1 (every $ c_j = 2 $ s and $ \gamma_j = 0.9 $, the most reaction mass inside the burst window;
bursts after half the decisions with legs piled near 0.01 s and own-instrument probability 0.6; a Markov-jump level
at both level bounds) and edge_2 ($ c_j = 20 $ s, $ \gamma_j = 0.4 $, the heaviest tail and the longest extrapolation;
spectral radius 0.719; bursts after half the decisions; a log-OU level at the spread bound). The reference's worst
errors there are 0.044 (matrix entry), 0.043 (spectral radius), 0.018 (endogenous) and 0.015 (abandoned), inside the
bounds, which the rule above derives from these fits too. The role conditional is exact:
`solution/evidence/gibbs_unit_test.txt` compares the sampler's candidate weights with brute-force complete-data
likelihood differences (worst 1.3e-12, no feasibility mismatch). Attainability on every hidden file: the reference
and two correct alternatives land within the bounds on every fit; the alternatives share the reference's role
conditional (below), so this shows robustness to the level model, the profile, the parent handling, the burst cap,
the fraction estimator, the seed and the sweep count, not to the sampler.

VALIDATION_PLACEHOLDER

**Controls** (negative science controls computed once outside the verifier by `dev/task-404488/runfit.py`, graded in
the verifier image by replaying their stored outputs, keyed by the SHA-256 of `trades.csv`; the oracle, the two correct
alternatives, baselines, exploits and probes run live; `control_results.json`, `control_margins.txt`):

CONTROLS_TABLE_PLACEHOLDER

Not run (author's decision): blind / model trials. Not run (time): local Harbor runs.
