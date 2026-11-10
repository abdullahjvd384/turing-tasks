# paired-salience-cascades

Write an estimator that recovers the response matrix, the response fractions, the variances of the conspecific and
heterospecific call salience and their correlation from 30-day passive-acoustic records of three species, with a
hidden salience pair per call of unstated joint law, unlabelled co-evoked call clusters and a randomly varying
activity level of unstated form, graded on hidden datasets.

## Difficulty

Counter-calling among animals is read off a mutually exciting (Hawkes) model of call times (Stowell et al. 2016).
Calls differ in how strongly they are answered, and in a mixed-species group they differ in WHO answers them: a
territorial song draws the caller's own species, an alarm or contact call draws the other species (Goodale et al.
2010; Magrath et al. 2015). Each call therefore carries a pair of saliences, `x` for conspecific and `y` for
heterospecific responses, and the scored quantities are `Var(x)`, `Var(y)` and `corr(x, y)` of their unstated joint
law, the two-audience analogue of the dispersion of individual reproductive numbers (Lloyd-Smith et al. 2005).

1. **Audience-specific salience (new crux).** The parent of a response is not recorded, so the numbers of conspecific
   and heterospecific responses of a call are latent, and the joint law is identified only by the cross-moment of
   the two counts of the same call. One salience per call (#393474's model, `scalar`) forces `corr = 1` and fails
   ⟨…⟩; independent saliences (`product`) force `corr = 0` and fail ⟨…⟩. Early responses are confounded with
   co-evoked calls (below) and pull a naive moment estimate of the correlation upwards: the reference takes the
   salience moments from the responses later than 2 s, where no co-evoked call can fall.
2. **Co-evoked calls (from #393534).** One stimulus evokes several calls of any species 0.2 to 2 s after the first
   call; they look like fast heterospecific responses of a salient call. Leaving them out (`nocm`) fails ⟨…⟩.
3. **Hidden activity level (from #381730).** The exogenous rate varies with a form that is not given (Markov jumps,
   log-Ornstein-Uhlenbeck, semi-Markov regimes); only a correlation and a spread bound are stated. GPT-6's pooled
   level smoother at widths of 6 and 30 minutes fails ⟨…⟩.

The data are synthetic, so the truth is known by construction. This is work for behavioural ecologists and
statisticians who fit self-exciting point processes to communication or contagion data.

**Physical premise** (story: one recorder at a territory boundary, three diurnal songbird species that forage
together as a mixed-species group sharing alarm and contact calls; `solution/evidence/premise_table.txt`):

| Quantity | Generated | Real-world | Citation |
|---|---|---|---|
| detected calls | 630-870 per species per day, 95-98 % between 04:00 and 21:00 | hundreds to thousands of vocalisations per territorial pair per day, mostly in the morning | Catchpole and Slater 2008; Robbins 1981a |
| day shape | near-silent night, dawn-chorus peak 0.75 h after sunrise, smaller evening peak | diurnal songbirds: dawn chorus, secondary evening peak | Staicer et al. 1996 |
| activity level | mean 1, log-sd 0.5-0.7, correlation time 30-60 min | foraging bouts, mate presence, intruders change calling over tens of minutes | Catchpole and Slater 2008; Robbins 1981b |
| co-evoked calls | 74-132 events per day, 1-4 extra calls 0.2-2 s after the first, 7-14 % of the calls | several birds call within seconds of a predator or disturbance | Magrath et al. 2015; Templeton et al. 2005 |
| reply floor and delay | floor 1.2 s (conspecific), 0.3 s (heterospecific); truncated Lomax, scale 2-6 s, exponent 1.0-1.5; medians 2.7-6.4 s and 1.8-5.5 s; 0.8-7 % after 60 s | counter-singing replies 0.5-2 s after the stimulus; alarm replies within 0.3-2 s, mobbing over minutes | Todt and Naguib 2000; Naguib and Mennill 2010; Templeton et al. 2005 |
| responses per call | conspecific `A[j][j]` 0.22-0.31; heterospecific column sums 0.32-0.38; spectral radius 0.59-0.62; response fractions 0.55-0.66 | members of mixed-species groups answer each other's alarm and contact calls | Goodale et al. 2010; Magrath et al. 2015 |
| salience pair | means 1, support [0, 8]^2, `Var` 1.07-1.78 per audience, `corr` -0.39 to +0.93 | call type sets the audience (territorial vs alarm: negative association); amplitude raises both (positive) | Marler 2004; Brumm and Ritschard 2011 |

Idealisations, all stated in the instruction: linear responses given the pair, one delay shape per evoking species
for both audiences, pairs independent of cause, time and history, independent levels between species (a shared
weather component changes the reference's answers by ⟨SHARED_DELTA⟩), complete detection, millisecond onsets.

**Expert time: about 26 hours** for a statistician who already fits Hawkes processes by EM: diagnostics and the choice
of latent structure (2 h), co-evoked clusters (4 h), the paired salience with a collapsed sweep and an unrestricted
two-dimensional law (6 h), finding and removing the co-evoked bias of the cross-moment (4 h), the level by
forward-filtering backward-sampling (4 h), validation on simulations of the stated class including its edges (4 h),
speed-up to fit the 600-s limit (2 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure. Every call's cause
(exogenous leader, co-evoked follower of an earlier leader within 2 s, or response to an earlier call within 600 s)
is updated by a Gibbs sweep in time order with the pairs integrated out: a response of species `i` to call `l` of
species `j` has weight `A[i][j] g_j(lag) E[x_l | n_l]` for `i = j` and `E[y_l | n_l]` for `i != j`, the posterior
means given the call's current conspecific and heterospecific response counts and its exposure. The joint law lives
on a 21 x 21 grid of [0, 8]^2: each sweep it takes 20 mixing-law EM steps (Lindsay 1995) and is then tilted in
Kullback-Leibler divergence (Csiszar 1975) to five moments estimated from the factorial moments of the imputed
responses later than 2 s, each call weighted by its kernel mass beyond 2 s; this removes the co-evoked confounding of
the early lags. Clusters have an unrestricted size law (Janossy ratios; Daley and Vere-Jones 2003), a free species
matrix and a delay histogram; the level is a Markov jump process on a 41-point log grid sampled by forward filtering
and backward sampling (Carter and Kohn 1994); a 96-bin daily profile. 300 sweeps, fixed seed, the second half
averaged, a 540-s guard. Approximations and their size: clusters capped at 10 followers, a 60-s / 41-point level grid,
a 0.4-step salience grid and the moment cut at 2 s (`exact_variant` changes the law step and the cut and agrees within
the tolerance), and a finite chain: ⟨calibration error ranges⟩. Run time ⟨…⟩. `solution/solve.sh` installs it and
runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 4881-4883 development, 48801-48806 hidden): exogenous calls are a Cox
process `L_i(t) base_i s_i(hour)` with a daylight day shape and a mean-1 level (jump, log-OU or semi-Markov, log-sd
0.5-0.7, correlation time 1800-3600 s), started stationary. With probability 0.12-0.20 a stimulus evokes
1 + Poisson(1.2), geometric (mean 2.2) or uniform (1 to 4) further calls at delays in [0.2, 2] s. Every call draws a
pair from a finite mixture: in a component `x = a_x F_x`, `y = a_y F_y` with mean-1 factors `F` that are 1 or a
rescaled Beta, independent (`ind`) or shared (`com`); exact moments in closed form (hidden: `Var` 1.11-1.78,
`corr` -0.39, 0, +0.92, -0.39, +0.56, +0.65). It evokes Poisson(`A[j][j] x`) conspecific and Poisson(`A[i][j] y`)
heterospecific responses at floor plus truncated-Lomax delays. Times rounded to the millisecond.

**Data and comparison with the reference** (`solution/evidence/synthetic_plots.txt`): ⟨plots⟩

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 61,517 to 76,455 calls, 30 days,
three species), one after another, as an unprivileged user (uid 59999) with the limits the instruction states (600 s
per run, 2 CPUs, 4096 MB, 10240 MB of disk). Isolation: seccomp no-network filter (`test_graded_offline`), package
allowlist (`test_package_allowlist`), the stated limits enforced on each run (`_sandbox` pins the program to two CPUs
and caps every file; `_Limits` measures CPU time, memory and stored bytes and stops a run over a limit;
`test_run_limits`), the deliverable made root-owned and read-only before the runs, no pipes, output used only on exit
status 0, every runner process, runner-owned file and IPC object removed before and after each run. **Reward path:**
the first thing `tests/test.sh` does, before anything can fail, is to clear anything planted and write
`reward.txt = 0` as root; the directory is then root-only until pytest has ended and every runner process is dead;
the verdict overwrites the zero in place, 1 only if pytest exits 0, and every other path (failed checks, collection
or internal error, the time bound, an error under `set -e`, `SIGTERM`, `SIGKILL`) ends with reward 0. The session
backstop of 4800 s cannot be reached by a program within the stated limits (probes at most 720 s + 6 x 600 s =
4320 s); `[verifier].timeout_sec = 5400`. `_contract` checks exactly the keys `response_matrix` (3 x 3),
`response_fraction` (3), `salience_variance` (2) and `salience_correlation` (one number), each key once, JSON numbers
(not strings or booleans) parsed exactly, finite, non-negative, fractions in [0, 1], the correlation in [-1, 1]. Then
every matrix entry within `TOL_A`, the spectral radius recomputed from the submitted matrix within `TOL_RHO`, every
fraction within `TOL_F`, both variances within `TOL_V` relative error and the correlation within `TOL_C`. The reward
is 1 only if all 40 checks pass: offline, package allowlist, run limits, the deliverable's presence, and six checks on
each of the six datasets. **Test report:** every check has its own CTRF record; each dataset has its own test class
(`TestHidden1` ... `TestHidden6`) rather than parametrized cases, because `pytest-json-ctrf` 0.3.5 would merge
parametrized cases into one record. Per-dataset errors go to `/logs/verifier/diagnostics.json` (never read by Harbor).

**Source of the expected values.** `tests/generate_data.py` (shipped) simulates every dataset in the cluster
representation, so every call carries its cause: the truth is the generating `A`, its spectral radius, the realised
share of response calls per species and `Var(x)`, `Var(y)`, `corr(x, y)` of the generating pair law (closed form).
Nothing is fitted. Inside the verifier image `python3 /tests/generate_data.py /tmp/regen` reproduces every hidden
file, `ground_truth.json` and the development files byte for byte (`solution/evidence/regeneration.txt`).

**Tolerances.** ⟨…⟩

**Identifiability.** ⟨…⟩

**Validation runs.** ⟨…⟩

**Controls.** ⟨table⟩

References: ⟨…⟩

Not run (author's decision): blind / model trials. Difficulty against the roster models is unproven.
