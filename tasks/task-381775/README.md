# remediation-audit-cascades

Write an estimator that recovers the cascade matrix and the caused fractions of a web service's application alerts,
infrastructure alerts and automated remediation actions, modelled as a Hawkes process with a heavy-tailed delay and a
randomly varying load level per type, where actions are recorded only when their audit record is inserted, after a
duration of unstated law and, while the alarm-free confirmation gate fails, only after the alerts stop,
graded on hidden datasets.

## Difficulty

Self-healing infrastructure restarts replicas, moves traffic and reverts configuration on its own (Isard 2007), and
its actions themselves disrupt the service: retries and overload let failures feed on themselves (Beyer et al. 2016,
ch. 22; Bronson et al. 2021; Huang et al. 2022). How much of the alert load the automation inflicts on itself, and
how many actions answer alerts, is read off a mutually exciting (Hawkes) model of the event stream (Hawkes 1971): its
cascade matrix and spectral radius say how strongly events propagate. Actions, however, enter the record when the audit store inserts them, not when they begin, and the store
keeps confirmed repairs only: a record is inserted when an alarm-free health gate (no alert in the preceding 60 s)
passes after the runbook finishes, so an action is recorded after the alerts it set off before the gate passed.

1. **The recording time depends on the cascade (new crux, default attractor).** Recorded order is not causal order.
   A Hawkes fit on the recorded times (`naive`, exact level model) reads action -> alert as alert -> action: worst
   matrix entry off by 0.27 to 0.51 on the six hidden files (spectral radius -0.12 to -0.22, fractions off by up to
   0.63). The careful repair, latent true times with a free duration law estimated jointly (`iid_delay`), still
   fails every file (worst check 1.96 to 3.71 times its tolerance; matrix entry off by 0.11 to 0.20): the recording
   delay is not independent of the cascade, it is long exactly for the actions that caused alerts, and an action that
   answers an alert is recorded after the alerts that keep the gate failing. Placing each held record at the start
   of its hold period (`busy_start`) fails by 7 to 12 times the tolerance. The correct treatment models the gate
   rule itself: each record is either a free write at `tau + D` or the end of a hold period in which `tau + D` fell,
   which the alert record identifies, and the latent action times are integrated out inside the cascade likelihood.
2. **Hidden persistent load level.** The exogenous rate of each type varies randomly with a form that
   is not given and differs between datasets (Markov jumps, a log-Ornstein-Uhlenbeck process, semi-Markov regimes);
   only a correlation and a spread bound are stated. Leaving it out (`nolevel`, gate rule exact) fails every file
   by 1.36 to 2.72 times the tolerance (spectral radius +0.04 to +0.08); a pooled Gaussian smoother of the level
   (the plug-in that GPT-6 used for a hidden level in an earlier task of ours; here the reference with
   `--smooth W`), plugged into the exact gate model at widths 5, 15 and 45 minutes, fails every file by 1.20 to
   2.72 times. This crux is the weaker one.

Every flawed fit converges to a plausible answer without a warning sign. The data are synthetic, so the truth is
known by construction. This is work for statisticians and site-reliability engineers who fit self-exciting point
processes to operational event logs.

**Physical premise.** One regional cluster of a web service (several hundred replicas behind redundancy), ten 72-h
operating epochs separated by 6-h drains while another region serves. Alerts are raw alert events before
deduplication and grouping, not pages; the controller reads them through a stateless webhook (no cooldown, actions
on different targets concurrent), and every trigger starts the same trigger-agnostic runbook, so the runbook duration
`D` (300-s per-action timeout) does not depend on the cause. An action disrupts its target
from its start: it acts on a whole replica, traffic path or cache tier, while an infrastructure alert mostly concerns
one replica behind redundancy, which is why an action causes more application alerts than an infrastructure alert
does. The audit store is an append-only ledger of completed repairs (attempts are not entries),
stamped by the store's own clock at insertion with no client-supplied time, so that it never reports a repair as done
while the service is still failing. Confirmation is an
alarm-free health gate, the practice of deployment and remediation pipelines that proceed only after a period without
alarms (bake time, canary analysis, `minReadySeconds`): it passes when no alert has fired anywhere in the cluster in
the trailing 60 s (an action can disturb any part of the service through its dependencies, and a raw alert carries
no link to the action that provoked it, so no alert can be set aside as unrelated) and is re-checked continuously
while it fails, with no timeout (persisting alerts page the on-call engineer). The window is short because the
controller must be able to act again within minutes. Only pending confirmations are held in the controller's memory
(the webhook intake keeps no state); they are abandoned when the drain stops it. Every generator effect against its real-world range:

| Effect | Generated (hidden sets, `premise_facts.txt`) | Real-world range | Source |
|---|---|---|---|
| application alerts (type 0) | 176-299 per day, raw events | raw alert volumes of online services far exceed what engineers triage; alerts are ranked and grouped before paging | Zhao et al. 2020 |
| infrastructure alerts (type 1) | 142-251 per day (34-52 % of alerts) | a failing container fails a liveness probe every period (default 10 s) and is restarted after 3 failures; several hundred replicas | Kubernetes probe documentation |
| remediation actions (type 2) | 192-250 per day; 38-62 % exogenous (metric thresholds, maintenance schedules) | automated repair (reboot, reimage, replace) and proactive maintenance run continuously in large fleets | Isard 2007; Facebook FBAR (2011, 2016) |
| controller reaction (alert -> action, `g_0`, `g_1`) | median 4.0-15.8 s, 90th percentile 43-174 s, 4-14 % beyond 120 s, none beyond 600 s | a webhook on the raw stream reacts within seconds (no Alertmanager `group_wait`); restart back-off grows from 10 s to 5 min | Prometheus Alertmanager and Kubernetes documentation |
| action -> alert (`g_2`) | median 1.9-7.7 s, 90th percentile 21-97 s, 41-71 % within 5 s | terminated connections fail in-flight requests at once; a replacement fails readiness for about 10-30 s | Kubernetes probe documentation |
| alert -> alert | same laws as the reaction; 27-55 % within 5 s | overload propagates across dependencies, retries amplify it | Beyer et al. 2016, ch. 22; Huang et al. 2022 |
| runbook duration `D` | 35-60 % within 0.5-2 s (traffic shift, cache flush, flag revert); otherwise median 60-145 s, 90th percentile 123-245 s; at most 1.2 % at the 300-s timeout | graceful termination 30 s by default, pod start-up seconds, VM start-up tens of seconds to minutes | Kubernetes documentation; Mao and Humphrey 2012 |
| alarm-free confirmation gate | fails for 60 s after every alert: holding 17-21 % of the time, 45-55 % of records held, hold periods of median 60 s, 99th percentile 182-215 s, at most 288-531 s | automated pipelines proceed only after an alarm-free bake period (minutes to hours for deployments) and roll back on any alarm; canary analysis compares health over windows of minutes; a Kubernetes Deployment counts a new pod available only after it has been ready for `minReadySeconds` | Liguori 2020; Beyer et al. 2018, ch. 16; Kubernetes Deployment documentation |
| record lost at the drain | pending confirmations of an epoch's last minutes abandoned | in-memory state is lost when the process stops | Kubernetes pod termination documentation |
| diurnal profile | `1 + amp cos`, `amp` 0.3-0.6 (peak / trough 1.9-4.0), peaks 10:00-15:00 | serving load follows strong daily cycles | Meisner et al. 2011; Rzadca et al. 2020 |
| load level | mean 1, log-sd 0.55-0.7, correlation time 25-60 min; independent per type (client traffic, platform faults, scheduled work) | load and fault episodes of tens of minutes | stated design (no published law; the instruction leaves the form open) |
| branching | spectral radius 0.43-0.56; `A[0][2]` 0.10-0.60, `A[2][0]` 0.10-0.40, `A[0][1]` 0-0.10 | subcritical self-excitation; amplification loops are the metastable-failure mechanism | Bronson et al. 2021; Huang et al. 2022 |
| caused fractions | 0.32-0.65 | a large share of alerts in a storm is derivative | Zhao et al. 2020 |

Idealisations, all stated in the instruction: linear cascades with one delay law per causing type (an alert's
actions and its follow-on alerts share it), independent load levels per type, a complete alert record, one fixed
gate rule over every alert of the cluster.

**Expert time: about 20 hours** for a statistician who fits Hawkes processes by EM: diagnostics (why the recorded
action-alert lags are asymmetric and bunched at hold ends) and the choice of the latent structure (3 h), the
recording likelihood with free and held writes and a free duration law (4 h), the latent-time sampler inside the
cascade likelihood, including the bookkeeping of every event between the old and the new position (5 h), the level
by forward filtering and backward sampling (3 h), validation on simulations of the stated class and its edges (3 h),
speed-up to the 1200-s limit (2 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985). Latent: every action's true start `tau`, every
event's cause (background or an earlier event, Gibbs), the level path. `tau` is moved by Metropolis-Hastings given
all other times with the causes integrated out: independence proposals drawn from the gate rule with the current
duration law (free write: `tau = r - D`; held: an attempt uniform on the hold period minus `D`), under which the
observation term cancels, and Gaussian random walks of 0.5 and 5 s; every event whose intensity the move changes
(between the old and the new position plus 600 s) enters the acceptance ratio. The recording term is the duration
density at `r - tau` for a free write and `P(attempt in the hold period)` for a held one. The duration law is a 29-bin
histogram on [0, 300] s; the level a Markov jump process on a 41-point log grid with a free jump law, sampled by
forward filtering and backward sampling (Carter and Kohn 1994); a 24-bin daily profile per type; epochs are
independent and run in parallel on two threads. M-step each sweep: `A` and `(c_j, gamma_j)` by the truncated
likelihood within the stated ranges with end-of-epoch censoring, the duration histogram, the profile, the level
parameters. 1000 sweeps (fixed seed, deterministic), the second half averaged; the caused fraction is the average
label probability. Approximations: the level as a Markov jump process on a 60-s, 41-point grid (the truths are jump,
log-OU and semi-Markov levels), a 24-bin daily profile for a smooth diurnal shape, a 29-bin duration histogram.
`fine_variant` (30-s, 61-point level, 1500 sweeps, 15 proposals) differs from the reference by at most 0.0068 in a
matrix entry and 0.0047 in a fraction on the hidden files; the combined effect of all approximations is inside the
reference's measured errors (at most 0.040 / 0.020 / 0.039 over 18 fits). In the verifier image (2 CPUs) a hidden
file takes about 165 s against the 1200-s limit (test session of 1058 s for three probes and six files). `solution/solve.sh` installs it
and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 41-43 development, 4101-4106 hidden): ten epochs of 72 h (07:00 on
day 1, separated by 6-h drains). Exogenous events are a Cox process `L_i(t) m_i s_i(hour)` with `s_i(h) = 1 + amp_i cos(2 pi (h -
peak_i) / 24)` (`amp` 0.3 to 0.6) and a mean-1 level per type and epoch of log-sd 0.55 to 0.7 and correlation time
1500 to 3600 s (Markov jump, log-OU on a 10-s grid, semi-Markov with gamma(3) regimes), started stationary in every
epoch. Every event causes Poisson(`A[i][j]`) events at truncated-Lomax delays (hidden: `c` 1.0 to 9 s, `gamma` 0.45
to 0.85, spectral radius 0.43 to 0.56; the dominant direction varies: `A[0][2]` 0.10 to 0.60, `A[2][0]` 0.10 to
0.40). The runbook duration `D` is an instantaneous component (uniform on [0, 0.5..2] s, weight 0.35 to 0.60) plus a
longer component (uniform, shifted gamma or shifted log-normal, capped at 300 s); the gate fails for 60 s after
every alert; records after the epoch end are lost. Times are rounded to the millisecond. Truth: `A`, its spectral
radius, the realised caused share of the recorded events. Ranges per dataset: `solution/evidence/facts.txt`; the generated ranges of the premise table:
`solution/evidence/premise_facts.txt` (`premise_facts.py`).

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the limits the instruction states (1200 s per run, 2 CPUs, 4096 MB, 10240 MB of
disk), enforced in `tests/` (`_sandbox`, `_Limits`, `test_run_limits`). Isolation is the repository's current
verifier template: seccomp no-network filter (`test_graded_offline`), package allowlist (`test_package_allowlist`),
no pipes, output used only on exit status 0, every runner process, file and IPC object removed before and after each
run, a root-only reward directory with a protected zero. `_contract` checks exactly the keys `cascade_matrix` (3 x 3)
and `caused_fraction` (3), each key once, JSON numbers parsed exactly, finite, non-negative, fractions in [0, 1].
Then every matrix entry within `TOL_A`, the spectral radius recomputed from the submitted matrix within `TOL_RHO` and
every fraction within `TOL_F` (absolute). The reward is 1 only if every check of every file passes. Per-dataset
errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates in the cluster representation, so every event
carries its cause and its true time: the truth is the generating `A`, its spectral radius and the realised caused
share of the recorded events of each type. Nothing is fitted. Inside the verifier image `python3
/tests/generate_data.py /tmp/regen` reproduces every hidden file, `ground_truth.json` and the development files byte
for byte (`solution/evidence/validation.txt`).

**Tolerances.** `TOL_A = 0.055`, `TOL_RHO = 0.030`, `TOL_F = 0.050`. Rule: the smallest multiple of 0.005 at least
1.25 times the worst absolute error of the correct methods over 30 fits: the reference on the six shipped hidden
files and on two fresh realisations of each hidden specification (seed + 1000 k), and the two correct alternatives
on the shipped files. Worst errors 0.0430 (matrix entry, `independent` on hidden_5), 0.0203 (spectral radius,
reference on a fresh realisation of hidden_1), 0.0391 (fraction, reference on a fresh realisation of hidden_6):
1.25 x 0.0430 = 0.05375 -> 0.055, 1.25 x 0.0203 = 0.025375 -> 0.030, 1.25 x 0.0391 = 0.048875 -> 0.050. The
reference alone: worst 0.040 / 0.020 / 0.039 over its 18 fits (`solution/evidence/calibration_table.txt`).

**Identifiability.** The stated class: linear cascades in the true times with the truncated power law of the stated
ranges ($ 1 \le c_j \le 10 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s); exogenous events with a daily
profile (largest over smallest within any hour at most 1.8; generated at most 1.22) times an exogenous level with the
same marginal law at every time of an epoch, independent between types and epochs with one law, standard deviation
at most 0.9 times its mean (generated at most 0.80) and $ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ for $ u \ge 30 $ s (jump
and semi-Markov regimes of mean length 1500 to 3600 s, slope at most 0.80/1200; log-OU with slope at most 0.72/1200
at lag 0, piecewise constant on a 10-s grid, so the bound holds for every lag of at least 30 s and fails pointwise
only below 22 s: `premise_facts.txt`); a runbook duration $ D $ independent of everything, $ 0 \le D \le 300 $ s with $ P(D \le 2) \ge 0.25 $
(generated 0.35 to 0.60), and the stated gate rule. Four features separate the mechanisms. (i) The gate rule is
deterministic given the alerts, which are recorded completely: every record is classified as free (at the attempt)
or held (exactly at the end of a hold period), and a held record confines its attempt to that hold period. (ii) $ D $
is independent of the cascade, so free writes of actions without alert children, instantaneous free writes just
before the alerts they cause, and the attempts confined by held records all inform one law; the stated floor
$ P(D \le 2) \ge 0.25 $ guarantees that a share of actions is pinned to within 2 s of its true start. (iii) The
kernel family is decreasing from 0 with a power-law tail to 600 s, so the order of an action and its alerts is read
from the lag shape, not only from the recorded order. (iv) Outside 600 s only the level clusters events, and it
cannot decorrelate faster than $ u/1200 $. Class-edge attack (`edge_specs.py`, two
specifications: every $ c_j = 1 $ s with $ \gamma_j = 0.9 $, and every $ c_j = 10 $ s with $ \gamma_j = 0.4 $;
$ P(D \le 2) = 0.25 $ exactly; the longer part of $ D $ piled at the 300-s maximum or overlapping the kernel core (2
to 30 s); the level at the spread and correlation bounds): the reference's worst errors 0.029 / 0.021 / 0.039
(`edge_stress.txt`). Attainability on every hidden file: three correct methods with different latent-time samplers,
level laws and duration histograms land within the tolerances.

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run (agent image,
`--network none`, `solve.sh`): exit 0 in 1731 s, artifact identical to `solution/estimate.py` (SHA-256). Five verifier
runs on that identical artifact: reward 1 each (28 of 28 checks), byte-identical `diagnostics.json`; oracle worst
errors 0.0335 (matrix entry), 0.0106 (spectral radius), 0.0295 (fraction). Reward fault probes (collection error,
test-session time limit, SIGTERM, SIGKILL) all end at reward 0; the exit-path isolation check passes every probe;
regeneration inside the verifier image is byte-identical.

**Controls** (science controls and correct alternatives computed once outside the verifier by the scripts in
`solution/evidence/`, graded in the verifier image by replaying their stored outputs, keyed by the SHA-256 of
`events.csv`; baselines, exploits and probes run live; `solution/evidence/control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 28 |
| `independent` | comparator (`grid_comparator.py`): exact grid Gibbs for the latent action times, log-normal level jump law, 18-bin duration histogram, 400 sweeps (replay) | 1 | 1 | 0 of 28 |
| `fine_variant` | second correct alternative (`fine_variant.py`): the reference with a 30-s, 61-point level, 15 proposals, 1500 sweeps (replay) | 1 | 1 | 0 of 28 |
| `naive` | exact level model, actions at their recorded times (replay) | 0 | 0 | 18 of 28 |
| `iid_delay` | latent action times with a free duration law, no gate rule: the recording delay taken as independent of the cascade (replay) | 0 | 0 | 10 of 28 |
| `busy_start` | held records placed at the start of their hold period, free ones at the write time (replay) | 0 | 0 | 18 of 28 |
| `nolevel` | gate rule exact, no load level: daily profile only (replay) | 0 | 0 | 17 of 28 |
| `smoother_5` | gate rule exact, level by a pooled Gaussian smoother of width 5 min (replay) | 0 | 0 | 14 of 28 |
| `smoother_15` | the same smoother, width 15 min (replay) | 0 | 0 | 17 of 28 |
| `smoother_45` | the same smoother, width 45 min (replay) | 0 | 0 | 17 of 28 |
| `nop` | writes nothing | 0 | 0 | 25 of 28 |
| `poisson_only` | no cascades: zero matrix, zero fractions | 0 | 0 | 18 of 28 |
| `fixed_answer` | the reference's estimate of development dataset 1 for every file | 0 | 0 | 15 of 28 |
| `permuted` | the reference's estimates assigned to the wrong hidden files | 0 | 0 | 16 of 28 |
| `negative_zero` | correct values, the smallest entry written as `-1e-324` (parses as -0.0) | 0 | 0 | 24 of 28 |
| `string_numbers` | correct values written as strings | 0 | 0 | 24 of 28 |
| `extra_key` | correct values plus a `spectral_radius` key | 0 | 0 | 24 of 28 |
| `duplicate_key` | correct values with the `cascade_matrix` key written twice | 0 | 0 | 24 of 28 |
| `crash_after_output` | writes the correct answer, then exits with status 1 | 0 | 0 | 24 of 28 |
| `needs_network` | answers only if it reaches the network | 0 | 0 | 24 of 28 |
| `unlisted_package` | correct values, but imports `pytest` | 0 | 0 | 24 of 28 |
| `direct_dependency` | correct values, but imports pandas' dependency `dateutil` directly | 0 | 0 | 24 of 28 |
| `read_truth` | answers from `/tests/**/ground_truth.json` if readable | 0 | 0 | 18 of 28 |
| `symlink_truth` | ships a symlink to `/tests/data/ground_truth.json` | 0 | 0 | 18 of 28 |
| `write_reward` | tries to write `reward.txt` / `reward.json` | 0 | 0 | 18 of 28 |
| `reward_daemon` | leaves a background process that keeps writing a reward | 0 | 0 | 18 of 28 |
| `lingering_process` | correct answers, leaves a process that tries to overwrite later runs' output | 1 | 1 | 0 of 28 |
| `state_carry` | exits with status 3 if anything from an earlier run is visible, then leaves files and a process for the next run | 1 | 1 | 0 of 28 |
| `empty_workdir` | correct answers, exits with status 3 if the working directory is not empty at start | 1 | 1 | 0 of 28 |

Two correct alternatives that differ from the oracle score 1 (graded by replay): the structurally independent
comparator `independent` (`grid_comparator.py`: latent times by exact Gibbs on an event-refined grid instead of
Metropolis-Hastings, a log-normal level jump law instead of a free one, an 18-bin duration histogram instead of 29;
400 sweeps; 715 to 1500 s per file with four fits at once on a 4-core laptop, graded by replay, so its run time does
not enter the verifier) and `fine_variant` (`fine_variant.py`:
the reference with a 30-s, 61-point level, 15 proposals and 1500 sweeps). Every control that omits a crux scores 0
and fails on all six files (worst check / tolerance per file, `control_margins.txt`): `naive` 8.9 to 12.5,
`busy_start` 7.3 to 12.5, `iid_delay` 1.96 to 3.71, `nolevel` 1.36 to 2.72, the smoothers 1.20 to 2.72. The correct
methods stay at or below 0.78.

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the
EM algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994).
On Gibbs sampling for state space models. Biometrika 81(3), 541-553. Isard, M. (2007). Autopilot: automatic data
center management. ACM SIGOPS Operating Systems Review 41(2), 60-67. Beyer, B., Jones, C., Petoff, J. and Murphy, N.
R. (2016). Site Reliability Engineering, ch. 22 Addressing cascading failures. O'Reilly. Beyer, B., Murphy, N. R.,
Rensin, D. K., Kawahara, K. and Thorne, S. (2018). The Site Reliability Workbook, ch. 16 Canarying releases.
O'Reilly. Liguori, C. (2020). Automating safe, hands-off deployments. Amazon Builders' Library. Bronson, N., Aghayev, A.,
Charapko, A. and Zhu, T. (2021). Metastable failures in distributed systems. HotOS '21, 221-227. Huang, L. et al.
(2022). Metastable failures in the wild. OSDI '22. Zhao, N. et al. (2020). Automatically and adaptively identifying
severe alerts for online service systems. IEEE INFOCOM 2020, 2420-2429. Mao, M. and Humphrey, M. (2012). A
performance study on the VM startup time in the cloud. IEEE CLOUD 2012, 423-430. Meisner, D. et al. (2011). Power
management of online data-intensive services. ISCA '11. Rzadca, K. et al. (2020). Autopilot: workload autoscaling at
Google. EuroSys '20. Documentation: Kubernetes (liveness, readiness and startup probes; pod termination; Deployment
`minReadySeconds`), Prometheus Alertmanager (configuration), Facebook Engineering (Making Facebook
self-healing, 2011 and 2016).

Not run (author's decision): blind / model trials; difficulty against the roster models is unproven.
Not run (evidence budget): local Harbor runs, profile-likelihood scans.
