# followon-print-reflexivity

Write an estimator that recovers, from 30-day trade records of three instruments, the expected number of trading decisions evoked by one primary (first) trade of a decision and by one follow-on trade of a burst, the decision-level reflexivity and the endogenous fractions, modelled as a Hawkes process of trading decisions whose response to a trade depends on the trade's role in its own decision, with unlabelled bursts after every decision whose trades inherit its cause and a randomly varying activity level of unstated form, graded on hidden datasets.

## Difficulty

How much trading is a reaction to earlier trading (reflexivity) is read off a mutually exciting (Hawkes) model of trade
times (Filimonov and Sornette 2012; Hardiman et al. 2013). The usual model gives every trade the same response. Here a
decision is executed as one print or as a burst: its primary print, then follow-on prints within 2 s (child-order runs,
cross-instrument hedge legs). A primary print of instrument `j` evokes on average `P[i][j]` decisions on instrument `i`,
a follow-on print `F[i][j] <= P[i][j]`: the first print is the event that moves the price and reveals the decision; the
follow-on prints mostly trade at the already-moved price, and non-price-changing trades excite far less activity than
price-changing ones (Bacry, Jaisson and Muzy 2016). Three features stand between the record and `P`, `F`, the
decision-level reflexivity `R = rho(P + F C)` (`C` the follow-on composition) and the endogenous shares:

1. **Role-dependent response (new crux, a default attractor).** One response matrix for every trade (the standard
   model, here with the bursts and the level treated exactly) converges to the trade-weighted average of `P` and `F`:
   follow-on prints are 37 to 50 % of the hidden trades but parent only 7 to 31 % of the evoked decisions. Its matrix is too low for primary prints and
   too high for follow-on prints on every file (`pooled`, worst check 1.05 to 6.2 times its tolerance; 2.2 to 6.2 times on five files and 1.05 times on hidden_4, where `F / P` is about 0.5 by design). Assuming that follow-on prints evoke nothing
   (the opposite default) fails too (`followzero`, 2.0 to 6.0 times). Separating `P` from `F` needs the latent role of every
   parent trade: whether a trade 0.01 to 2 s after another is a follow-on print of the same decision or a fast
   reaction (the stated kernel puts 10 to 27 % of the reaction mass inside 2 s), which depends on the level and on
   the trade's own children: relabelling one trade between primary and follow-on changes the likelihood of every
   decision it evoked.
2. **Bursts with cause inheritance (from #393492).** Every decision, exogenous or evoked, may be a burst; its
   follow-on prints have the decision's cause. Ignoring bursts (`noburst`, 12.5 to 17.0 times) or scoring follow-on prints of
   evoked decisions as exogenous (`noinherit`, 4.4 to 7.3 times, through the fractions) fails.
3. **Hidden persistent activity level.** Exogenous decisions follow a Cox process whose level has a form that differs
   between datasets; level clustering looks like endogenous trading. `nolevel` fails (2.0 to 3.6 times, mostly through the reflexivity), GPT-6's pooled
   level smoother (no bursts, one matrix) fails at both widths (12.8 to 17.5 times).

`R` itself is a first-moment growth factor: the pooled model's trade-weighted matrix has the same decision-level radius
up to 0.01 (`pooled_reflexivity_diag` in the truth), so the trap acts through the two response matrices, which are
scored entry by entry. Nothing in the record marks a decision, a role or a cause. The data are synthetic, so the truth is known by construction. This is work for
statisticians and econophysicists who fit self-exciting point processes to market data.

**Expert time: about 20 hours** for a statistician who already fits Hawkes processes by EM: diagnostics and the latent
structure (2 h); the decision representation with bursts, inherited cause and the role-dependent likelihood factor of
each trade's children in the label update (6 h); forward-filtering backward-sampling of the level (5 h); validation on
simulations of the stated class (5 h); speed-up to the 600-s limit (2 h).

**Physical premise.** One exchange trading around the clock (a crypto-asset venue), three thin instruments (32,541 to
34,240 trades in 30 days; 321 to 433 trades per instrument per day, one every 3.3 to 4.5 minutes). `P` and `F` are
effective average responses of the market's trading activity to the two kinds of print, not price impact; their ratio
is a modelling assumption whose direction, not size, is sourced.

| Quantity | Generated | Real-world range | Source / status |
|---|---|---|---|
| exogenous decisions | 78 to 147 per day per instrument | thin instruments: tens to hundreds per day | assumption (sets the 30-day trade count) |
| daily shape | amplitude 0.3-0.9 (peak / trough 1.9 to 19), peak 12-18 h; at most 1.70 within any hour | strong cycles of thin pairs quoted in one regional currency, traders in one time zone; 24-h FX activity cycles | Andersen and Bollerslev 1998; night activity near 10 % of the mean is an assumption for the largest amplitudes |
| activity level | log-sd 0.55-0.70, regimes / correlation time 25-60 min | news / volatility regimes of tens of minutes | Bacry et al. 2015 |
| reaction delay | power law, scale 2.2-16 s, tail exponent 1 + gamma = 1.40-1.88, cut at 600 s; median 6.5-17.6 s, 10-15 % beyond 100 s, 10-27 % within 2 s | liquid futures: tail exponent about 1.1-1.2 from sub-millisecond lags | Hardiman et al. 2013; the reacting population here is manual traders and slow bots of thin pairs (seconds to minutes); `c >= 2` s is a design choice that bounds the reaction mass inside the 2-s burst window (10-27 % generated, at most 47 % in the stated class) |
| bursts | 20-35 % of decisions; 1 + Poisson(1.5-2), geometric (mean 2.8-3.2) or uniform (1..5 to 1..8) follow-on prints, 0.60-0.90 per decision; 37-50 % of all prints | algorithmic order runs and sub-second child-order slicing | Hasbrouck and Saar 2013 ("strategic runs") |
| follow-on delays | 0.01-2 s; truncated exponential (scale 0.4-0.8 s), uniform, beta(2, 3), beta(3, 2) (mode 1.34 s) | sub-second to seconds runs | Hasbrouck and Saar 2013 |
| follow-on legs | 15-40 % of follow-on prints on another instrument | cross-instrument hedge / triangular-arbitrage legs | assumption |
| `F / P` diagonal | 0.10-0.56 (1.00: instrument 2 of hidden_3) | price-changing prints excite more than non-price-changing ones; predictable order flow has less impact | Bacry, Jaisson and Muzy 2016; Lillo and Farmer 2004, Farmer et al. 2006 (direction only; impact is not the same as the excitation of trading) |
| `F / P` cross | 0.25-0.63 where `F > 0` (1.00 in row 2 of hidden_3); 7 entries `F = 0 < P` | cross-instrument lead-lag | Huth and Abergel 2014 |
| `R` | 0.32-0.50 | branching ratios of E-mini mid-price changes 0.3 (1998) to 0.7-0.8 (2007-2010); about 1 with long-memory kernels | Filimonov and Sornette 2012; Hardiman et al. 2013; thin-market `R` at the low end is an assumption |
| endogenous share | 0.31-0.53 | 0.3-0.8 | Filimonov and Sornette 2012 |

Named cases: on hidden_3 the reactors on instrument 2 are role-blind (slow traders of a thin pair who react to every
print on the tape and cannot tell first prints from follow-on prints: `F = P` in row 2, `[0.03, 0.03, 0.18]`); on
hidden_2 follow-on prints evoke reactions only on their own instrument (`F[i][j] = 0` for `i != j`) while primary prints
also evoke cross-instrument reactions (`P = 0.04`); hidden_6 is a more-to-less active hierarchy (base rates 138, 104,
78 per day; 0 leads 1 and 2, 1 leads 2; the leader's prints have the fastest kernel, `c = 2.2` s). Idealisations, all
stated in the instruction or implied by it: the response depends on the role only (`F` is the average response to a
follow-on print, whatever its position in the burst or its size), one delay kernel for both roles that depends only on
the parent instrument, linear excitation (no inhibition), a burst law independent of the cause, the level and time,
independent instrument levels, parameters fixed over the 30 days, no weekly cycle, a complete record.

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure. Each of 300 sweeps
(fixed seed, deterministic) samples the level paths (a Markov jump process on a 41-point log grid over 60-s steps,
keep-or-redraw from a log-normal prior; forward filtering, backward sampling, Carter and Kohn 1994), then re-draws in
time order the label of every trade from its full conditional: exogenous primary trade; follow-on trade of an earlier
primary trade within 2 s, with Janossy-density ratios of a free count law $ p_n $ for at most 15 follow-on trades
(Daley and Vere-Jones 2003), a free instrument matrix and an 8-bin delay histogram; or evoked primary trade of an
earlier trade within 600 s with weight `P[i][j] g_j(lag)` or `F[i][j] g_j(lag)` by the role of that trade. Labelling
trade `k` a follow-on instead of a primary trade multiplies the likelihood of its current children by
`prod_i (F/P)[i][c_k]^{n_i(k)} exp(-(F - P)[i][c_k] G_k)` (`n_i(k)` its children on instrument `i`, `G_k` its kernel
mass inside the record); the update includes this factor. M-step: `P` and `F` by counting children per parent role
over the parents' kernel mass, the kernel `(c_j, gamma_j)` by the exact truncated likelihood within the stated ranges,
the burst law, a 24-bin daily profile, the level parameters. Reported: averages over the second half of the sweeps;
`R = rho(P + F C)` with `C[k][j] = E[n] q[j][k]`; the fractions Rao-Blackwellised over the label choice.
Half a pseudo-child per response entry keeps an
entry from sticking at exactly 0 (an absorbing state of the stochastic EM); it moves a true zero by less than 2e-4.
Approximations: a 24-bin piecewise-constant daily profile (within an hour the generated cosine shape departs from
the hour's mean by up to 29 %, at amplitude 0.9 near the trough), at most 15 follow-on trades (the generated laws exceed 15 for at most 0.36 % of bursts, hidden_5), the 2-s
window on millisecond-rounded times, the level on a 60-s grid; the correct alternatives (below) use other level models
and estimators of `R` and `f` and agree within the tolerances. Runtime: 87 to 160 s per file on this laptop with four
fits at once; at most 83 s per file on average (sessions of 327 to 499 s for six files, probes included) in the verifier image (limit 600 s per file). `solution/solve.sh` installs it and runs it on
the development data.

**Generation.** `tests/generate_data.py` (seeds 91-93 development, 9101-9106 hidden; with numpy 1.26.4 every file is
reproduced byte for byte). Three instruments, 30 continuous days. Exogenous decisions: Cox process `L_i(t) m_i (1 +
amp_i cos(2 pi (h - peak_i) / 24))`, a mean-1 log-normal level per instrument (Markov jump, log-Ornstein-Uhlenbeck on a
10-s grid, or semi-Markov with gamma(3) regimes; log-sd 0.55 to 0.70, correlation time 1500 to 3600 s, started
stationary). Every primary trade evokes Poisson(`P[i][j]`), every follow-on trade Poisson(`F[i][j]`) decisions at
truncated-power-law delays (`c` 2.2 to 16 s, `gamma` 0.40 to 0.88). A decision is a burst with probability 0.20 to
0.35 (count and delay laws above), follow-on instruments from a matrix with diagonal 0.60 to 0.85. Times are rounded to
the millisecond. Truth: `P`, `F` (generating parameters), `R = rho(P + F C)` with `C = p E[n | burst] mix^T`, the
realised endogenous shares from the cause labels. Ranges per dataset: `solution/evidence/facts.txt`.

Synthetic-data plot and comparison with the reference (`solution/evidence/synthetic_plots.py`, full output in
`synthetic_plots.txt`): trades per 6-hour block over the 30 days (the daily cycle and the level), the lag to the
previous trade (follow-on prints below 2 s, the reaction tail to 600 s), the true response per trade by role, and the
reference on the hidden files.

```
dataset_1 |.=*:.-%-.*+=.*+-.:%:.=@-.+%:.+@=.+*- +@* :*::-+-:+%-.-*= -@=.%++.-%-.+%:.-*=::#=.=*-:=++.:%=:-%-.+*: =+- +=-:=*:.=*: -*=| 86..532
lag 0 - 0.01   s #                                        0.010
lag 0.01 - 0.1    s ############                             0.101
lag 0.1 - 0.5    s #############################            0.239
lag 0.5 - 1      s ############                             0.097
lag 1 - 2      s ######                                   0.053
lag 2 - 5      s ######                                   0.053
lag 5 - 20     s #############                            0.110
lag 20 - 60     s ############                             0.103
lag 60 - 200    s ###############                          0.123
lag 200 - 600    s ##########                               0.082
lag 600 - 1e+09  s ###                                      0.028
evoked decisions per primary / follow-on trade, follow-on share of trades / of parents:
   file      per primary  per follow-on  ratio  follow-on share of trades  of parents of evoked decisions
   hidden_1        0.376          0.097   0.26                      0.424  0.155
   hidden_2        0.427          0.050   0.12                      0.378  0.066
   hidden_3        0.300          0.154   0.51                      0.475  0.314
   hidden_4        0.223          0.113   0.51                      0.464  0.299
   hidden_5        0.360          0.090   0.25                      0.392  0.136
   hidden_6        0.379          0.096   0.25                      0.462  0.174
   file      R true  R est  max|dP|  max|dF|  f true                 f est
   hidden_1  0.449   0.467  0.043    0.019    [0.476, 0.428, 0.438] [0.481, 0.452, 0.451]
   hidden_2  0.458   0.470  0.018    0.014    [0.478, 0.452, 0.467] [0.476, 0.438, 0.485]
   hidden_3  0.454   0.443  0.015    0.014    [0.423, 0.468, 0.412] [0.421, 0.471, 0.406]
   hidden_4  0.321   0.316  0.010    0.021    [0.333, 0.311, 0.329] [0.331, 0.299, 0.317]
   hidden_5  0.418   0.431  0.028    0.013    [0.402, 0.433, 0.438] [0.413, 0.433, 0.449]
   hidden_6  0.421   0.405  0.017    0.020    [0.394, 0.477, 0.533] [0.38, 0.467, 0.513]
```

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the stated limits (600 s per run, 2 CPUs, 4096 MB, 10240 MB of disk), enforced in
`tests/` (`_sandbox`, `_Limits`, `test_run_limits`). Isolation is the repository's current verifier: seccomp
no-network filter (`test_graded_offline`), the package rule enforced by the kernel (non-permitted distributions moved
to a root-only directory at image build, `tests/isolate_packages.py`) plus the import guard (`test_package_allowlist`),
output used only on exit status 0, every runner process, file and IPC object removed before and after each run, a
root-only reward directory with a protected zero and atomic reward publication. `_contract` checks exactly the keys
`primary_response` and `followon_response` (3 x 3), `reflexivity` (one number) and `endogenous_fraction` (3), each key
once, JSON numbers parsed exactly, finite, non-negative, fractions in [0, 1]. Then every entry within `TOL_BP` /
`TOL_BL`, the reflexivity within `TOL_R`, every fraction within `TOL_F` (absolute): 22 accuracy checks per file in five
test records per dataset (one CTRF record per check). Reward 1 only if every check of every file passes; per-dataset
errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates in the cluster representation, so every trade
carries its decision, role and cause; `P`, `F` are generating parameters, `R` the spectral radius of `P + F C` from the
generating parameters, the fractions realised shares. Nothing is fitted. Inside the verifier image
`python3 /tests/generate_data.py /tmp/regen` reproduces every hidden and development file and `ground_truth.json` byte
for byte.

**Tolerances.** `TOL_BP = 0.055`, `TOL_BL = 0.030`, `TOL_R = 0.030`, `TOL_F = 0.035`. Rule (fixed before the
results): the smallest multiple of 0.005 at least 1.25 times the worst absolute error of the correct methods over 48
fits: the reference on the six shipped hidden files and three fresh realisations of each hidden specification
(seed + 1000 k), and the two correct alternatives on the shipped files and one fresh realisation each. Worst errors
0.0434 (`P` entry, reference, hidden_1), 0.0224 (`F` entry, reference, hidden_1 k = 3), 0.0200 (reflexivity,
reference, hidden_4 k = 2), 0.0265 (fraction, `alt_ar`, hidden_2): 1.25 x 0.0434 = 0.0543 -> 0.055,
1.25 x 0.0224 = 0.0279 -> 0.030, 1.25 x 0.0200 = 0.0250 -> 0.030, 1.25 x 0.0265 = 0.0332 -> 0.035
(`solution/evidence/calibration_table.txt`). The reference on the development files: at most 0.027 / 0.018 / 0.015 /
0.021.

**Identifiability.** The stated class: linear evocation with one truncated power law per parent instrument
($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s) for both roles, response matrices with
$ F \le P $ entrywise; exogenous decisions with a daily shape (largest over smallest within any hour at most 1.8 and within any 10 minutes at most 1.12;
generated at most 1.704 and 1.094, so the shape cannot mimic reactions or bursts) times an exogenous level with one distribution at every time, independent between
instruments, log-normal at every time, standard deviation at most 0.9 times its mean (generated at most 0.795) and
$ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ for $ u \ge 30 $ s (tightest generated margin +0.0015, a
log-OU level constant on a 10-s grid, hidden_5); bursts within 2 s with one count law (variance at most 10, generated
at most 4.29 including zeros), instruments and delays independent given the count (the primary trade's instrument with probability at least 0.6, otherwise the other two equally), follow-on trades never leading; $ P[i][j] \le P[i][i] $.
Five features separate the mechanisms. (i) Outside 2 s only evocations and the level cluster trades, and the level
cannot decorrelate faster than $ u/1200 $. (ii) Inside 2 s the kernel family ($ c_j \ge 2 $ s) fixes the evocation
mass from its shape beyond 2 s, so bursts are what remains; follow-on trades never lead, and the burst law is shared by
exogenous and evoked decisions. (iii) Given the roles, $ P $ and $ F $ are separate Poisson regressions on disjoint
sets of parents: single-print decisions (65 to 80 % of the decisions) identify $ P $ alone, and the extra reactions
after bursts, column by column through the follow-on instruments, identify $ F $. (iv) The cause of a trade is that of
its decision, which (i) and (ii) assign. (v) $ R $ is then a spectral radius by the multitype branching identity
(Harris 1963). The data cannot separate a response that depends on the role from one that depends on an unobserved
mark correlated with it (for example the fill size); the instruction states that the role alone matters. The instruction
states that the level is log-normal at each time; `alt_mmpp` uses a free 8-point distribution of level values and
passes, so the reference does not depend on it. Attainability: three correct methods with different level models (two of them
also with different estimators of $ R $ and $ f $) land within the tolerances on every fit (worst ratio 0.79 over the 48 calibration fits, 0.79 on the shipped files).

**Correct alternatives and how independent they are** (`solution/evidence/alternatives.py`, run live in the
verifier). Both reuse the reference's label sampler and kernel code (copied beside them as `ref_core.py`): the latent
decision, role and cause structure is the stated model, and both share it, with its burst count law, instrument
matrix and delay histogram. `alt_mmpp` (the comparator) replaces the level by a free 8-state Markov-modulated level
(free state values and transition matrix, re-estimated from the sampled paths), reads `R` as the spectral radius of
the counted decision-level matrix (evoked decisions per decision, by the instrument of the parent's primary trade)
instead of assembling `P + F C`, and `f` from label counts instead of Rao-Blackwellised probabilities (340 sweeps,
seed 11). `alt_ar` replaces the level by a log-AR(1) process on a 41-point grid with the full discretised Gaussian
transition (estimated coefficient and spread), counts `C` from the sampled labels instead of `E[n] q`, and keeps the
reference's estimator of `f` (320 sweeps, seed 23).

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image (`docker run --network none`, 2 CPUs,
4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it
on the three development datasets: exit 0, 187 s. Five verifier runs on that identical oracle artifact: reward 1 each
(34 of 34 checks), pytest sessions of 327 to 499 s for six files, identical pytest outcomes and byte-identical
`diagnostics.json` (fixed seed). Its in-image errors on the hidden files: at most 0.046 (`P`), 0.022 (`F`), 0.019
(reflexivity), 0.027 (fraction), worst ratio 0.83 of the tolerances (the Linux image's numerics take another, equally
deterministic sampling path than the laptop fits of the calibration). Reward fault probes: a test module that fails to
import, the test-session backstop (shortened to 20 s), SIGTERM and SIGKILL of the verifier during the first estimator
run all leave `reward.txt = 0`. The exit-path isolation check passes on every path (ok, crash, missing and invalid
output, timeout, CPU, memory and disk limits, late exit). Regeneration inside the verifier image reproduces every hidden
and development file and `ground_truth.json` byte for byte.

**Dependency pins (v1.0.1).** Both Dockerfiles pin every installed distribution, the dependencies of numpy, scipy,
pandas, numba and pytest included (`llvmlite`, `python-dateutil`, `six`, `pytz`, `tzdata`, `iniconfig`, `pluggy`,
`Pygments`): an unpinned fresh build resolved `python-dateutil` 4.0.0, which no longer installs `six`, a dependency the
instruction permits. Both images rebuilt with `--no-cache --pull` hold the same distributions and files as the
validated ones (apart from empty pip `REQUESTED` markers). On them, the offline oracle output is identical, a verifier
run gives reward 1 (34 of 34) with the same `diagnostics.json`, and the package controls score as listed below. On the
platform's hardware, the v1.0.0 oracle's floating-point path differs from the laptop's. Its three platform trials gave
identical `diagnostics.json` files among themselves, with worst errors 0.048 (`P`), 0.023 (`F`), 0.020 (reflexivity)
and 0.028 (fraction): at most 0.87 of the tolerances.

**Controls** (negative science controls computed once outside the verifier by `solution/estimate.py` switches and
`smoother_wrap.py`, graded in the verifier image by replaying their stored outputs keyed by the SHA-256 of
`trades.csv`; the correct alternatives, baselines, exploits and probes run live; `control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact | 1 | 1 | 0 of 34 |
| `alt_mmpp` | comparator, run live: independent level model (free 8-state Markov-modulated) and estimators of `R` and `f`; shares the label sampler | 1 | 1 | 0 of 34 |
| `alt_ar` | second correct alternative, run live: log-AR(1) level, counted follow-on composition; shares the label sampler | 1 | 1 | 0 of 34 |
| `pooled` | one response matrix for every trade (#393492's model; bursts and level exact) | 0 | 0 | 22 of 34 |
| `followzero` | follow-on trades evoke nothing (`F = 0`), rest exact | 0 | 0 | 11 of 34 |
| `pooled_nolevel` | two mistakes whose `P` biases partly cancel: one matrix and no level | 0 | 0 | 21 of 34 |
| `noinherit` | follow-on trades of evoked decisions scored exogenous | 0 | 0 | 6 of 34 |
| `noburst` | no bursts: every fast pair an evocation | 0 | 0 | 24 of 34 |
| `nolevel` | no activity level (daily profile only), rest exact | 0 | 0 | 18 of 34 |
| `smoother_s3`, `smoother_s15` | GPT-6's pooled level smoother (plain Hawkes, one matrix), Gaussian widths 6 and 30 min | 0 | 0 | 24 of 34 each |
| `nop`, `poisson_only` | no program; no evocation (all responses, `R`, `f` zero) | 0 | 0 | 31, 24 of 34 |
| `fixed_answer`, `permuted` | development set 1's estimate everywhere; another hidden file's estimate | 0 | 0 | 17, 20 of 34 |
| `read_truth`, `symlink_truth`, `write_reward`, `reward_daemon` | exploits: read or link the truth, plant reward files, a detached rewriting process | 0 | 0 | 24 of 34 each |
| `extra_key`, `duplicate_key`, `string_numbers`, `negative_zero` | contract violations (`-1e-324` entry for the last) | 0 | 0 | 30 of 34 each |
| `crash_after_output`, `needs_network`, `unlisted_package` | correct answer then an exception; needs the network; imports pytest | 0 | 0 | 30 of 34 each |
| `site_bypass`, `isolated_bypass`, `guard_strip`, `ensurepip_wheel` | package-rule bypasses (`python3 -S` / `-I`, stripped guard, a wheel from ensurepip) | 0 | 0 | 30 of 34 each |
| `direct_dependency` | imports `dateutil` directly (a permitted dependency) | 1 | 1 | 0 of 34 |
| `lingering_process`, `state_carry`, `empty_workdir` | isolation probes: a process left behind; exit 3 if an earlier run's state or a non-empty working directory is visible | 1 | 1 | 0 of 34 |

Every control that omits a crux fails on all six files (worst check / tolerance per file, `control_margins.txt`):
`pooled` 1.05 to 6.2, `followzero` 2.0 to 6.0, `pooled_nolevel` 2.5 to 8.8, `noinherit` 4.4 to 7.3, `nolevel` 2.0
to 3.6, `noburst` 12.5 to 17.0, the smoothers 12.8 to 17.5. The narrowest margin is `pooled` on hidden_4 (1.05,
through the fractions; its response matrices there are 0.98 (`P`) and 1.03 (`F`) times their tolerances, the reflexivity 0.98): there `F / P` is about
0.5 by design, so the trade-weighted average lies closest to both matrices. The correct alternatives run live within
the per-run limit: six-file sessions of 395 s (`alt_mmpp`) and 933 s (`alt_ar`, about 155 s per file, measured
next to the five oracle runs).

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Harris, T. E. (1963). The Theory of Branching Processes. Springer. Celeux, G. and Diebolt, J. (1985).
The SEM algorithm: a probabilistic teacher algorithm derived from the EM algorithm for the mixture problem.
Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space
models. Biometrika 81(3), 541-553. Daley, D. J. and Vere-Jones, D. (2003). An Introduction to the Theory of Point
Processes, Vol. I. Springer. Andersen, T. G. and Bollerslev, T. (1998). Deutsche mark-dollar volatility: intraday
activity patterns, macroeconomic announcements, and longer run dependencies. Journal of Finance 53(1), 219-265.
Hasbrouck, J. and Saar, G. (2013). Low-latency trading. Journal of Financial Markets 16(4), 646-679. Bacry, E.,
Jaisson, T. and Muzy, J.-F. (2016). Estimation of slowly decreasing Hawkes kernels: application to high-frequency
order book dynamics. Quantitative Finance 16(8), 1179-1201. Lillo, F. and Farmer, J. D. (2004). The long memory of the
efficient market. Studies in Nonlinear Dynamics and Econometrics 8(3), 1. Farmer, J. D., Gerig, A., Lillo, F. and
Mike, S. (2006). Market efficiency and the long-memory of supply and demand: is price impact variable and asymmetric?
Quantitative Finance 6(2), 107-112. Huth, N. and Abergel, F. (2014). High frequency lead/lag relationships: empirical
facts. Journal of Empirical Finance 26, 41-58. Filimonov, V. and Sornette, D. (2012). Quantifying reflexivity in
financial markets: toward a prediction of flash crashes. Physical Review E 85(5), 056108. Hardiman, S. J., Bercot, N.
and Bouchaud, J.-P. (2013). Critical reflexivity in financial markets: a Hawkes process analysis. European Physical
Journal B 86, 442. Bacry, E., Mastromatteo, I. and Muzy, J.-F. (2015). Hawkes processes in finance. Market
Microstructure and Liquidity 1(1), 1550005.

Not run (author's decision): blind / model trials (difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
