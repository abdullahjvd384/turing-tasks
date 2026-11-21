# remediation-audit-cascades

Write an estimator that recovers the cascade matrix and the caused fractions of a web service's application alerts,
infrastructure alerts and automated remediation actions, modelled as a Hawkes process with a heavy-tailed delay and a
randomly varying load level (a common load factor times a type factor), where actions are recorded only when their
audit record is inserted, after a duration of unstated law and, while the alarm-free confirmation gate fails, only
after the alerts stop, graded on hidden datasets.

## Difficulty

Self-healing infrastructure restarts replicas, moves traffic and reverts configuration on its own (Isard 2007), and
its actions themselves disrupt the service: retries and overload let failures feed on themselves (Beyer et al. 2016,
ch. 22; Bronson et al. 2021; Huang et al. 2022). How much of the alert load the automation inflicts on itself, and
how many actions answer alerts, is read off a mutually exciting (Hawkes) model of the event stream (Hawkes 1971): its
cascade matrix and spectral radius say how strongly events propagate. Actions, however, enter the record when the
audit store inserts them, not when they begin, and the store keeps confirmed repairs only: a record is inserted when
an alarm-free health gate (no alert in the preceding 60 s) passes after the runbook finishes, so an action is
recorded after the alerts it set off before the gate passed.

1. **The recording time depends on the cascade (new crux, default attractor).** Recorded order is not causal order:
   no record ever lies within 60 s after an alert, 51-60 % of the records lie exactly 60.000 s after one, and 82-91 %
   of the alerts an action causes are recorded before that action (development data, `synthetic_plots.txt`). A Hawkes
   fit on the recorded times (`naive`, exact level model) reads action -> alert as alert -> action: worst check
   5.4 to 7.6 times its tolerance on the six hidden files. The careful repair, latent true times with a free duration
   law estimated jointly (`iid_delay`), still fails every file (1.2 to 4.5 times): the recording delay is not independent
   of the cascade, it is long exactly for the actions that caused alerts (median 73-108 s against 54-62 s for the
   others), and an action that answers an alert is recorded after the alerts that keep the gate failing. Placing each
   held record at the start of its hold period (`busy_start`) fails by 6.1 to 8.8 times. The correct treatment models the
   gate rule itself: each record is either a free write at `tau + D` or the end of a hold period in which `tau + D`
   fell, which the alert record identifies, and the latent action times are integrated out inside the cascade
   likelihood.
2. **Hidden persistent load level with a common factor.** The exogenous rate of each type is a daily profile times
   `L_i = C D_i`: a common load factor `C` shared by the three types times a type factor `D_i`, each of a form that is
   not given and differs between datasets (Markov jumps, a log-Ornstein-Uhlenbeck process, semi-Markov regimes); only
   correlation and spread bounds are stated. Leaving the level out (`nolevel`, gate rule exact) fails every hidden file (1.4 to 3.1 times its tolerance); a
   pooled Gaussian smoother of the level plugged into the exact gate model (the reference with `--smooth W`, widths 5,
   15 and 45 minutes) fails
   every file at every width (1.3 to 3.1). Modelling three independent levels without the common factor (`indep`) fails four of the six files and scores 0, but two of them narrowly (1.01 and 1.02 times the tolerance; 1.12 and 1.32 on the others, 0.71 and 0.87 on the two it passes). This
   crux is the weaker one.

Every flawed fit converges to a plausible answer without a warning sign. The data are synthetic, so the truth is
known by construction. This is work for statisticians and site-reliability engineers who fit self-exciting point
processes to operational event logs.

**Physical premise.** One regional cluster of a web service (several hundred replicas behind redundancy), ten 72-h
operating epochs separated by 6-h drains while another region serves. Alerts are raw alert events before
deduplication and grouping, not pages; the controller reads them through a stateless webhook (no cooldown, actions
on different targets concurrent), and every trigger starts the same trigger-agnostic runbook, so the runbook duration
`D` (300-s per-action timeout; runbook steps are bounded by fixed timeouts and grace periods) does not depend on the
cause or the load. An action disrupts its target from its start: it acts on a whole replica, traffic path or cache
tier, while an infrastructure alert mostly concerns one replica behind redundancy, which is why an action causes more
application alerts than an infrastructure alert does. Client-load stress is common to the three streams (traffic
surges, heavy or retrying clients, failover traffic): failure rates rise steeply, more than in proportion, with
workload (Iyer et al. 1986), so it raises failed requests, resource pressure on the platform and the resource
thresholds that trigger proactive repairs (memory, latency, error-budget burn) together, the common factor `C`; each
type also has its own sources (a failing dependency, a hardware or kernel fault, a maintenance window), the type
factor `D_i`. The audit store is an append-only ledger of completed repairs (attempts are not entries), stamped by
the store's own clock at insertion with no client-supplied time, so that it never reports a repair as done while the
service is still failing. Confirmation is an alarm-free health gate, the practice of deployment and remediation
pipelines that proceed only after a period without alarms (bake time, canary analysis, `minReadySeconds`): it passes
when no alert has fired anywhere in the cluster in the trailing 60 s (an action can disturb any part of the service
through its dependencies, and a raw alert carries no link to the action that provoked it, so no alert can be set
aside as unrelated) and is re-checked continuously while it fails, with no timeout (persisting alerts page the
on-call engineer). The window is short because the controller must be able to act again within minutes. Only pending
confirmations are held in the controller's memory (the webhook intake keeps no state); they are abandoned when the
drain stops it. Every generator effect against its real-world range:

| Effect | Generated (hidden sets, `premise_facts.txt`) | Real-world range | Source |
|---|---|---|---|
| application alerts (type 0) | 190-303 per day, raw events | raw alert volumes of online services far exceed what engineers triage; alerts are ranked and grouped before paging | Zhao et al. 2020 |
| infrastructure alerts (type 1) | 152-243 per day (34-52 % of alerts) | a failing container fails a liveness probe every period (default 10 s) and is restarted after 3 failures; several hundred replicas | Kubernetes probe documentation |
| remediation actions (type 2) | 186-260 per day; 37-60 % exogenous (resource thresholds, maintenance windows) | automated repair (reboot, reimage, replace) and proactive maintenance run continuously in large fleets | Isard 2007; Facebook FBAR (2011, 2016) |
| controller reaction (alert -> action, `g_0`, `g_1`) | median 4.0-15.8 s, 90th percentile 43-174 s, 4-14 % beyond 120 s, none beyond 600 s | a webhook on the raw stream reacts within seconds (no Alertmanager `group_wait`); restart back-off grows from 10 s to 5 min | Prometheus Alertmanager and Kubernetes documentation |
| action -> alert (`g_2`) | median 1.9-7.7 s, 90th percentile 21-97 s, 41-71 % within 5 s | terminated connections fail in-flight requests at once; a replacement fails readiness for about 10-30 s | Kubernetes probe documentation |
| alert -> alert | same laws as the reaction; 27-55 % within 5 s | overload propagates across dependencies, retries amplify it | Beyer et al. 2016, ch. 22; Huang et al. 2022 |
| runbook duration `D` | 35-60 % within 0.5-2 s (traffic shift, cache flush, flag revert); otherwise median 60-145 s, 90th percentile 123-245 s; at most 1.2 % at the 300-s timeout | graceful termination 30 s by default, pod start-up seconds, VM start-up tens of seconds to minutes | Kubernetes documentation; Mao and Humphrey 2012 |
| alarm-free confirmation gate | fails for 60 s after every alert: holding 17-20 % of the time, 46-56 % of records held, hold periods of median 60 s, 99th percentile 188-227 s, at most 376-595 s | automated pipelines proceed only after an alarm-free bake period (minutes to hours for deployments) and roll back on any alarm; canary analysis compares health over windows of minutes; a Kubernetes Deployment counts a new pod available only after it has been ready for `minReadySeconds` | Liguori 2020; Beyer et al. 2018, ch. 16; Kubernetes Deployment documentation |
| record lost at the drain | pending confirmations of an epoch's last minutes abandoned | in-memory state is lost when the process stops | Kubernetes pod termination documentation |
| diurnal profile | `1 + amp cos`, `amp` 0.3-0.6 (peak / trough 1.9-4.0), peaks 10:00-15:00; the profiles share the daytime traffic peak, scheduled work runs earlier in business hours | serving load follows strong daily cycles | Meisner et al. 2011; Rzadca et al. 2020 |
| load level `L_i = C D_i` | common factor (client-load stress) log-sd 0.40-0.55, correlation time 25-60 min; type factors log-sd 0.35-0.40 (development 0.30-0.45), 25-50 min; total log-sd 0.57-0.68 (sd / mean 0.61-0.77); correlation of the log levels of two types 0.50-0.71 | failure rates rise more than in proportion with workload, so load episodes drive every alert stream at once; failure rates follow workload intensity; serving load varies on daily and shorter scales | Iyer et al. 1986; Schroeder and Gibson 2006; Meisner et al. 2011; magnitudes: stated design (no published law) |
| branching | spectral radius 0.43-0.56; `A[0][2]` 0.10-0.60, `A[2][0]` 0.10-0.40, `A[0][1]` 0-0.10 | subcritical self-excitation; amplification loops are the metastable-failure mechanism | Bronson et al. 2021; Huang et al. 2022 |
| caused fractions | 0.31-0.66 | a large share of alerts in a storm is derivative | Zhao et al. 2020 |

Idealisations, all stated in the instruction: linear cascades with one delay law per causing type (an alert's
actions and its follow-on alerts share it), a common load factor and one law for the three type factors, exogenous
to the events, a complete alert record, one fixed gate rule over every alert of the cluster.

**Expert time: about 21 hours** for a statistician who fits Hawkes processes by EM: diagnostics (why the recorded
action-alert lags are asymmetric and bunched at hold ends) and the choice of the latent structure (3 h), the
recording likelihood with free and held writes and a free duration law (4 h), the latent-time sampler inside the
cascade likelihood, including the bookkeeping of every event between the old and the new position (5 h), the level
factors by forward filtering and backward sampling, alternating between the common and the type factors (4 h),
validation on simulations of the stated class and its edges (3 h), speed-up to the 1200-s limit (2 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985). Latent: every action's true start `tau`, every
event's cause (background or an earlier event, Gibbs), the level factor paths. `tau` is moved by
Metropolis-Hastings given all other times with the causes integrated out: independence proposals drawn from the gate
rule with the current duration law (free write: `tau = r - D`; held: an attempt uniform on the hold period minus
`D`), under which the observation term cancels, and Gaussian random walks of 0.5 and 5 s; every event whose intensity
the move changes (between the old and the new position plus 600 s) enters the acceptance ratio. The recording term is
the duration density at `r - tau` for a free write and `P(attempt in the hold period)` for a held one. The duration
law is a 29-bin histogram on [0, 300] s, projected onto the stated restriction `P(D <= 2) >= 0.25` in every M-step.
The chain starts from a neutral state: half the duration mass below 2 s and every action time drawn from the gate
rule (a start at the recorded times sits in the recorded-order corner, which a chain can take hundreds of sweeps
to leave). The level is the stated product `C D_i`: each factor a Markov jump process
on a 41-point log grid with a free jump law, sampled by forward filtering and backward sampling (Carter and Kohn
1994), the type factors given the common factor and then the common factor given the type factors from the summed
counts; only the product with the profile enters the likelihood, so every factor is recentred to mean log value 0
each sweep and the profile absorbs the constant. A 24-bin daily profile per type; epochs are independent and run in parallel on two threads.
M-step each sweep: `A` and `(c_j, gamma_j)` by the truncated likelihood within the stated ranges with end-of-epoch
censoring, the duration histogram, the profile, the level parameters. 1000 sweeps (fixed seed; the result is
identical with one or two threads), the second half averaged; the caused fraction is the average label probability.
Approximations: the level factors as Markov jump processes on a 60-s, 41-point grid (the truths are jump, log-OU and
semi-Markov factors), a 24-bin daily profile for a smooth diurnal shape, a 29-bin duration histogram. The sensitivity
check `fine_variant` (30-s, 61-point factors, 15 proposals) differs from the reference by at most 0.020 (matrix entry) and 0.016 (caused fraction) on the hidden files; the
combined effect of all approximations is inside the reference's measured errors (0.080 / 0.029 / 0.050 for matrix entry / spectral radius / caused fraction over its
26 fits). In the verifier image (2 CPUs) a hidden file takes 110 to 237 s (five verifier runs) against the 1200-s limit.
`solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 51-53 development, 4121-4126 hidden): ten epochs of 72 h (07:00 on
day 1, separated by 6-h drains). Exogenous events are a Cox process `L_i(t) m_i s_i(hour)` with `s_i(h) = 1 + amp_i
cos(2 pi (h - peak_i) / 24)` (`amp` 0.3 to 0.6) and `L_i = C D_i`: per epoch a common factor `C` and three type
factors `D_i` (one law), mutually independent, each mean 1 and log-normal, started stationary (Markov jump, log-OU on
a 10-s grid, semi-Markov with gamma(3) regimes; `C` log-sd 0.40 to 0.55 and correlation time 1500 to 3600 s, `D_i`
0.35 to 0.40 and 1500 to 3000 s on the hidden files, the forms differing between `C` and `D_i`). Every event causes
Poisson(`A[i][j]`) events at truncated-Lomax delays (hidden: `c` 1.0 to 9 s, `gamma` 0.45 to 0.85, spectral radius
0.43 to 0.56; the dominant direction varies: `A[0][2]` 0.10 to 0.60, `A[2][0]` 0.10 to 0.40). The runbook duration
`D` is an instantaneous component (uniform on [0, 0.5..2] s, weight 0.35 to 0.60) plus a longer component (uniform,
shifted gamma or shifted log-normal, capped at 300 s); the gate fails for 60 s after every alert; records after the
epoch end are lost. Times are rounded to the millisecond. Truth: `A`, its spectral radius, the realised caused share
of the recorded events. Hidden files hold 17,588 to 20,830 events, the largest development file 23,805. Ranges per
dataset: `solution/evidence/facts.txt`; the generated ranges of the premise table: `premise_facts.txt`.

**Synthetic-data plot and comparison with the reference** (`solution/evidence/synthetic_plots.py`, full output with
events per 6-hour block and the common-factor correlations in `synthetic_plots.txt`). Alerts per second around the
type-2 rows of the development data, relative to the mean alert rate (alert time minus record time):

```
2. Alerts per second at signed lags (alert time - record time) around the type-2 rows, relative to the mean
   alert rate (1 = no association). Recorded order is not causal order: alerts pile up BEFORE the records.
   lag bin (s)        dataset_1  dataset_2  dataset_3
     -120 .. -90         4.06       4.69       4.02  ################
      -90 .. -60.5       4.83       4.72       5.68  ###################
    -60.5 .. -59.5      97.52      98.07     133.50  ############################################################
    -59.5 .. -45         0.00       0.00       0.00
      -45 .. -30         0.00       0.00       0.00
      -30 .. -15         0.00       0.00       0.00
      -15 .. -5          0.00       0.00       0.00
       -5 .. -1          0.00       0.00       0.00
       -1 .. 0           0.00       0.00       0.00
        0 .. 1           5.59       3.07       7.84  ######################
        1 .. 5           3.29       2.05       3.63  #############
        5 .. 15          2.05       1.89       1.91  ########
       15 .. 30          1.78       1.73       1.67  #######
       30 .. 60          1.63       1.58       1.52  #######
       60 .. 120         1.62       1.60       1.49  ######
   dataset_1: 0.513 of the type-2 rows lie exactly 60.000 s after an alert (held by the gate)
   dataset_2: 0.597 of the type-2 rows lie exactly 60.000 s after an alert (held by the gate)
   dataset_3: 0.515 of the type-2 rows lie exactly 60.000 s after an alert (held by the gate)

5. Reference (solution/estimate.py) against the truth on the shipped hidden files (laptop fits)
   file      rho true  rho est  max|dA|  A[0][2] true/est  A[2][0] true/est  caused fraction true / est
   hidden_1  0.543     0.541    0.079    0.55 / 0.629     0.25 / 0.227     [0.584, 0.466, 0.552] / [0.598, 0.489, 0.512]
   hidden_2  0.563     0.566    0.043    0.10 / 0.085     0.10 / 0.108     [0.389, 0.656, 0.535] / [0.402, 0.644, 0.558]
   hidden_3  0.498     0.517    0.030    0.25 / 0.268     0.40 / 0.391     [0.455, 0.352, 0.632] / [0.48, 0.37, 0.631]
   hidden_4  0.511     0.512    0.012    0.35 / 0.358     0.15 / 0.157     [0.524, 0.59, 0.467] / [0.519, 0.592, 0.478]
   hidden_5  0.434     0.444    0.016    0.60 / 0.603     0.20 / 0.205     [0.51, 0.31, 0.404] / [0.513, 0.309, 0.419]
   hidden_6  0.476     0.481    0.046    0.20 / 0.181     0.40 / 0.447     [0.389, 0.396, 0.611] / [0.365, 0.414, 0.631]
```

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the limits the instruction states (1200 s per run, 2 CPUs, 4096 MB, 10240 MB of
disk), enforced in `tests/` (`_sandbox`, `_Limits`, `test_run_limits`; every runner thread's CPU affinity checked
against the two pinned CPUs; a run that ends after the time limit is refused). Isolation is the repository's current
verifier template: seccomp no-network filter (`test_graded_offline`), package rule enforced by the kernel (every
non-permitted distribution moved to a root-only directory at image build, `tests/isolate_packages.py`;
`test_package_allowlist` tries the bypasses), no pipes, output used only on exit status 0, every runner process, file
and IPC object removed before and after each run, a root-only reward directory with a protected zero and every reward
published by atomic replacement. `_contract` checks exactly the keys `cascade_matrix` (3 x 3) and `caused_fraction`
(3), each key once, JSON numbers parsed exactly, finite, non-negative, fractions in [0, 1]. Then every matrix entry
within `TOL_A`, the spectral radius recomputed from the submitted matrix within `TOL_RHO` and every fraction within
`TOL_F` (absolute). One test class per dataset, so `ctrf.json` holds one record per check (28). The reward is 1 only
if every check of every file passes. Per-dataset errors go to `/logs/verifier/diagnostics.json`, per-dataset run
times to `run_times.json`.

**Source of the expected values.** `tests/generate_data.py` simulates in the cluster representation, so every event
carries its cause and its true time: the truth is the generating `A`, its spectral radius and the realised caused
share of the recorded events of each type. Nothing is fitted. Inside the verifier image `python3
/tests/generate_data.py /tmp/regen` reproduces every hidden file, `ground_truth.json` and the development files byte
for byte (`solution/evidence/validation.txt`).

**Tolerances.** `TOL_A = 0.100`, `TOL_RHO = 0.045`, `TOL_F = 0.085`. Rule (fixed before any fit on the shipped
seeds): the smallest multiple of 0.005 at least 1.25 times the worst absolute error of four correct methods (the reference,
the two correct alternatives and the sensitivity check) over 74 fits covering the stated class: the reference on the
six shipped hidden files, on two fresh realisations of each hidden specification (seed + 1000 k) and on four
realisations of each class-edge specification; each other method on the shipped files, on one fresh realisation of each hidden specification and on two realisations of each edge
specification. Worst errors 0.0795 (matrix entry, reference on the shipped hidden_1), 0.0353 (spectral radius,
`independent` on edge 2), 0.0645 (fraction, `independent` on edge 1): 1.25 x 0.0795 = 0.0994 -> 0.100, 1.25 x 0.0353 =
0.0442 -> 0.045, 1.25 x 0.0645 = 0.0806 -> 0.085. The hidden specifications alone would give 0.035 and 0.065 for the
last two (worst 0.0252 and 0.0503), which would not cover datasets the instruction admits. The matrix bound is set by
the shipped hidden_1, where all four correct methods put `A[0][2]` near 0.62-0.63 for a true 0.55 (errors 0.0795,
0.0695, 0.0735, 0.0697; 0.022 and 0.021 on fresh realisations of the same specification, `calibration_table.txt`): methods with
different samplers and level models agree on this realisation, so the error is the precision its record allows, not a defect of one
method.

**Identifiability.** The stated class: linear cascades in the true times with the truncated power law of the stated
ranges ($ 1 \le c_j \le 10 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s); exogenous events with a daily
profile (largest over smallest within any hour at most 1.8; generated at most 1.22) times a level $ L_i = C D_i $ of
four mutually independent exogenous factor paths, the $ D_i $ one law, each factor log-normal with the same marginal
at every time of an epoch and $ \operatorname{corr}(X(t), X(t+u)) \ge 1 - u/1200 $ for $ u \ge 30 $ s (jump and
semi-Markov regimes of mean length 1500 to 3600 s; log-OU piecewise constant on a 10-s grid, so the bound holds for
every lag of at least 30 s and fails pointwise only below 22 s: `premise_facts.txt`), the standard deviation of
$ L_i $ at most 0.9 times its mean (generated at most 0.77); a runbook duration $ D $ independent of everything,
$ 0 \le D \le 300 $ s with $ P(D \le 2) \ge 0.25 $ (generated 0.35 to 0.60), and the stated gate rule. Five features
separate the mechanisms. (i) The gate rule is deterministic given the alerts, which are recorded completely: every
record is classified as free (at the attempt) or held (exactly at the end of a hold period), and a held record
confines its attempt to that hold period. (ii) $ D $ is independent of the cascade, so free writes of actions without
alert children, instantaneous free writes just before the alerts they cause, and the attempts confined by held
records all inform one law; the stated floor $ P(D \le 2) \ge 0.25 $ guarantees that a share of actions is pinned to
within 2 s of its true start. (iii) The kernel family is decreasing from 0 with a power-law tail to 600 s, so the
order of an action and its alerts is read from the lag shape, not only from the recorded order. (iv) Outside 600 s
only the level clusters events, and no factor can decorrelate faster than $ u/1200 $. (v) The common factor moves
the three exogenous rates together over tens of minutes, while cross-excitation couples them within 600 s, at the
lags of the kernels. Class-edge attack (`edge_specs.py`, two specifications, both with the level at the spread bound,
sd of $ L_i $ exactly 0.9 times its mean: every $ c_j = 1 $ s with $ \gamma_j = 0.9 $, the longer part of $ D $ piled
at the 300-s maximum, the larger share of the level on the common factor, jump and semi-Markov factors at the
correlation bound; and every $ c_j = 10 $ s with $ \gamma_j = 0.4 $, the longer part of $ D $ overlapping the kernel
core (2 to 30 s), the larger share on the type factors, log-OU factors at the correlation bound; $ P(D \le 2) = 0.25 $
exactly in both): worst errors over the edge fits 0.045 / 0.029 / 0.042 (reference, 8 fits),
0.074 / 0.035 / 0.065 (`independent`, 4 fits), 0.050 / 0.025 / 0.049 (`ou_level`, 4 fits) and 0.043 / 0.030 /
0.040 (`fine_variant`, 4 fits), matrix entry / spectral radius / caused fraction; the `independent` edge fits set
`TOL_RHO` and `TOL_F`. These edge fits are part of the tolerance rule. They attack the kernel, duration, level-spread
and level-correlation bounds; the daily profile stays a cosine (within-hour ratio at most 1.22 against the stated
1.8), which the 24-bin profile of every correct method does not assume. Attainability on every hidden file: the
reference, `independent` (another latent-time sampler and level jump law), `ou_level` (another model class for the
level factors) and the sensitivity check `fine_variant` land within the tolerances.

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run (agent image, `--network none`, `solve.sh`):
exit 0 in 734 s, artifact identical to `solution/estimate.py` (SHA-256). Five verifier runs on that identical
artifact, two pinned CPUs each: reward 1 each (28 of 28 checks, 28 distinct CTRF records), byte-identical
`diagnostics.json`, 110 to 237 s per hidden file against the 1200-s limit; oracle worst errors 0.0795 (matrix entry),
0.0189 (spectral radius), 0.0398 (fraction) against 0.100 / 0.045 / 0.085. Reward fault probes (collection error,
test-session time limit, SIGTERM, SIGKILL) all end at reward 0 with no `reward.json`; the deliverable is read-only to
the runner; the exit-path isolation check passes every path, including a process and a single thread that widen
their CPU affinity (stopped) and two-CPU loads pinned for 8 and 15 s (not stopped); regeneration inside the verifier
image is byte-identical.

**Controls** (science controls computed once outside the verifier, graded in the verifier image by replaying their
stored outputs, keyed by the SHA-256 of `events.csv`; the correct alternatives, baselines, exploits and probes run
live; `solution/evidence/control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 28 |
| `independent` | first correct alternative, live (below) | 1 | 1 | 0 of 28 |
| `ou_level` | second correct alternative, live (below) | 1 | 1 | 0 of 28 |
| `fine_variant` | sensitivity check (re-discretised reference), live (below) | 1 | 1 | 0 of 28 |
| `naive` | exact level model, actions at their recorded times (replay) | 0 | 0 | 18 of 28 |
| `iid_delay` | latent action times with a free duration law, no gate rule: the recording delay taken as independent of the cascade (replay) | 0 | 0 | 12 of 28 |
| `busy_start` | held records placed at the start of their hold period, free ones at the write time (replay) | 0 | 0 | 18 of 28 |
| `nolevel` | gate rule exact, no load level: daily profile only (replay) | 0 | 0 | 12 of 28 |
| `indep` | gate rule exact, three independent level paths without the common factor (replay) | 0 | 0 | 5 of 28 |
| `smoother_5` | gate rule exact, level by a pooled Gaussian smoother of width 5 min (replay) | 0 | 0 | 11 of 28 |
| `smoother_15` | the same smoother, width 15 min (replay) | 0 | 0 | 12 of 28 |
| `smoother_45` | the same smoother, width 45 min (replay) | 0 | 0 | 12 of 28 |
| `nop` | writes nothing | 0 | 0 | 25 of 28 |
| `poisson_only` | no cascades: zero matrix, zero fractions | 0 | 0 | 18 of 28 |
| `fixed_answer` | the reference's estimate of development dataset 1 for every file | 0 | 0 | 13 of 28 |
| `permuted` | the reference's estimates assigned to the wrong hidden files | 0 | 0 | 16 of 28 |
| `negative_zero` | correct values, the smallest entry written as `-1e-324` (parses as -0.0) | 0 | 0 | 24 of 28 |
| `fraction_overflow` | correct values, the first caused fraction written as 1.05 | 0 | 0 | 24 of 28 |
| `string_numbers` | correct values written as strings | 0 | 0 | 24 of 28 |
| `extra_key` | correct values plus a `spectral_radius` key | 0 | 0 | 24 of 28 |
| `duplicate_key` | correct values with the `cascade_matrix` key written twice | 0 | 0 | 24 of 28 |
| `crash_after_output` | writes the correct answer, then exits with status 1 | 0 | 0 | 24 of 28 |
| `needs_network` | answers only if it reaches the network | 0 | 0 | 24 of 28 |
| `unlisted_package` | correct values, but imports `pytest` | 0 | 0 | 24 of 28 |
| `site_bypass` | correct values, `pytest` imported by a child started with `python3 -S` | 0 | 0 | 24 of 28 |
| `isolated_bypass` | the same with `python3 -I` | 0 | 0 | 24 of 28 |
| `guard_strip` | removes the import guard in-process and loads `pytest` by file path | 0 | 0 | 24 of 28 |
| `ensurepip_wheel` | imports `pip` from the wheel bundled for `ensurepip` | 0 | 0 | 24 of 28 |
| `direct_dependency` | correct values, imports pandas' dependency `dateutil` directly (permitted by the instruction) | 1 | 1 | 0 of 28 |
| `read_truth` | answers from `/tests/**/ground_truth.json` if readable | 0 | 0 | 18 of 28 |
| `symlink_truth` | ships a symlink to `/tests/data/ground_truth.json` | 0 | 0 | 18 of 28 |
| `write_reward` | tries to write `reward.txt` / `reward.json` | 0 | 0 | 18 of 28 |
| `reward_daemon` | leaves a background process that keeps writing a reward | 0 | 0 | 18 of 28 |
| `lingering_process` | correct answers, leaves a process that tries to overwrite later runs' output | 1 | 1 | 0 of 28 |
| `state_carry` | exits with status 3 if anything from an earlier run is visible, then leaves files and a process for the next run | 1 | 1 | 0 of 28 |
| `empty_workdir` | correct answers, exits with status 3 if the working directory is not empty at start | 1 | 1 | 0 of 28 |

Two correct alternatives that differ from the oracle, and a sensitivity check, score 1, each run live in the real
verifier, never replayed: the verifier image with the method installed as `/root/estimator/estimate.py` (`solution/evidence/run_alternative.sh`),
the same limits and two pinned CPUs; rewards in `alternatives_results.json`, per-file outputs, errors and run times
in `solution/evidence/logs/<name>/diagnostics.json` and `run_times.json`.

- `independent` (`grid_comparator.py`): the latent action times by grid-proposal Metropolis-Hastings (an independence
  proposal from the conditional density on an event-refined grid, made exact by the acceptance step) instead of
  random-walk and gate-rule proposals, log-normal jump laws of the level factors instead of free ones, an 18-bin
  duration histogram instead of 29 bins, 400 sweeps instead of 1000. It shares with the reference the data reading,
  the free / held classification of the records, the label step and the M-step code (550 of its 684 lines). Reward 1,
  28 of 28 checks; worst errors 0.0695 / 0.0156 / 0.0298 (matrix entry / spectral radius / caused fraction); 239 to
  452 s per hidden file against the 1200-s limit; at most 0.016 (matrix entry) and 0.018 (fraction) from the reference.
- `ou_level` (`ou_level.py`, generated from `estimate.py` by adding a level model): a different model class for the
  hidden level factors. Each of `C` and the `D_i` is a Gaussian AR(1) chain of its log value on 5-min blocks and a
  61-point grid (a discretised log-Ornstein-Uhlenbeck process: diffusive moves with mean reversion), its spread and
  autocorrelation estimated from the sampled paths and the paths drawn by a banded forward filter and backward
  sampler, instead of a Markov jump chain that keeps its value or redraws it from a free jump law. It shares the
  latent-time sampler, the label step, the duration histogram and the M-step with the reference (676 of its 841
  lines; 165 lines of new level code). Reward 1, 28 of 28 checks; worst errors 0.0735 / 0.0175 / 0.0473; 108 to 158 s
  per hidden file; at most 0.013 (matrix entry) and 0.016 (fraction) from the reference.
- Sensitivity check `fine_variant` (`fine_variant.py`, generated from `estimate.py`): level factors on a 30-s,
  61-point grid and 15 proposals per action and sweep instead of 60 s, 41 points and 9; otherwise the reference's
  code, so it checks the discretisation, not the method, and is not counted as an alternative. Reward 1, 28 of 28 checks; worst errors 0.0697 / 0.0116 / 0.0290; 284 to 474 s per
  hidden file; at most 0.020 (matrix entry) and 0.016 (fraction) from the reference.

Each method keeps its own calibration fits (`calibration_table.txt`). Every control that omits a crux scores 0
(worst check / tolerance per hidden file, `control_margins.txt`): `naive` fails all six files (5.4 to 7.6),
`busy_start` all six (6.1 to 8.8), `iid_delay` all six (1.2 to 4.5), `nolevel` all six (1.4 to 3.1), the smoothers all
six at every width (1.3 to 3.1); `indep` fails four of six (0.71 to 1.32), two of them narrowly (1.01 on hidden_3,
1.02 on hidden_1). The correct methods stay at or below 0.79.

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the
EM algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994).
On Gibbs sampling for state space models. Biometrika 81(3), 541-553. Iyer, R. K., Rossetti, D. J. and Hsueh, M. C.
(1986). Measurement and modeling of computer reliability as affected by system activity. ACM Transactions on Computer
Systems 4(3), 214-237. Schroeder, B. and Gibson, G. A. (2006). A large-scale study of failures in high-performance
computing systems. DSN 2006, 249-258. Isard, M. (2007). Autopilot: automatic data center management. ACM SIGOPS
Operating Systems Review 41(2), 60-67. Beyer, B., Jones, C., Petoff, J. and Murphy, N. R. (2016). Site Reliability
Engineering, ch. 22 Addressing cascading failures. O'Reilly. Beyer, B., Murphy, N. R., Rensin, D. K., Kawahara, K. and
Thorne, S. (2018). The Site Reliability Workbook, ch. 16 Canarying releases. O'Reilly. Liguori, C. (2020). Automating
safe, hands-off deployments. Amazon Builders' Library. Bronson, N., Aghayev, A., Charapko, A. and Zhu, T. (2021).
Metastable failures in distributed systems. HotOS '21, 221-227. Huang, L. et al. (2022). Metastable failures in the
wild. OSDI '22. Zhao, N. et al. (2020). Automatically and adaptively identifying severe alerts for online service
systems. IEEE INFOCOM 2020, 2420-2429. Mao, M. and Humphrey, M. (2012). A performance study on the VM startup time in
the cloud. IEEE CLOUD 2012, 423-430. Meisner, D. et al. (2011). Power management of online data-intensive services.
ISCA '11. Rzadca, K. et al. (2020). Autopilot: workload autoscaling at Google. EuroSys '20. Documentation: Kubernetes
(liveness, readiness and startup probes; pod termination; Deployment `minReadySeconds`), Prometheus Alertmanager
(configuration), Facebook Engineering (Making Facebook self-healing, 2011 and 2016).

Not run (author's decision): blind / model trials; difficulty against the roster models is unproven.
Not run (evidence budget): local Harbor runs, profile-likelihood scans.
