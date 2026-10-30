# rough-volatility-inference

Write an estimator that recovers the small-scale roughness exponent H of log-volatility from fifteen years of noisy one-minute prices, when a smooth multi-week volatility component of unknown form may sit on top of the rough one and the microstructure-noise level changes from day to day. Graded on hidden datasets.

## Difficulty

Whether volatility is "rough" is an open question in financial econometrics. Gatheral, Jaisson &
Rosenbaum (2018) regressed the log of the variogram of daily log realized variance on the log lag
and found a Hurst exponent H ≈ 0.1 for log-volatility across hundreds of assets. Two lines of
criticism followed:

- **The proxy.** Cont & Das (2022) and Fukasawa, Takabatake & Westphal (2022) showed that the
  estimator itself distorts roughness, because realized variance is a noisy, integrated proxy.
- **The scales.** Bennedsen, Lunde & Pakkanen (2022) showed that roughness is a *small-scale*
  property that must be separated from the large-scale behaviour of volatility (persistence,
  several factors). Multi-factor models fit the same daily data.

This task adds two features of real high-frequency data to the stated rough-volatility model.
Each one makes the natural estimator wrong.

1. **Multi-scale volatility.** Log-volatility is `X = Y + Z`. `Y` is a rough fractional OU
   process with Hurst exponent H, which is the graded quantity and equals the small-scale
   roughness of X. `Z` is a smooth component that moves over a few weeks, with unknown form,
   size and timescale. Three hidden sets have it.
2. **Microstructure noise whose size changes from day to day.** Liquidity varies, so the noise
   variance differs between days (Hansen & Lunde 2006; Bandi & Russell 2008); the noisiest day
   is about twice as noisy as the quietest. The other three hidden sets have it.

Volatility is never observed, only prices, so every route goes through a noisy proxy. Every
natural estimator runs cleanly, returns a plausible H, and is wrong:

- **One-minute realized variance with a noise correction.** This is the standard
  high-frequency move. With day-to-day varying noise, the correction is wrong on every day, and
  the error is shared by every block of that day. That holds for a pooled level, a rolling
  window or each day's own estimate: from one day of one-minute returns the noise level has
  roughly 70% relative error. The shared error dwarfs the small-scale variation that identifies
  H, so H comes out 0.4–0.6 too high. This is what a blind agent's program did on this task.
- **The state-of-the-art proxy model fitted to the whole spectrum.** This is a Whittle
  likelihood of the aliased, integrated fOU spectrum plus measurement noise, on daily or on
  30-minute block proxies; it is what solved the previous version of this task. A single fOU
  cannot hold the multi-week variation, so the fit trades it for smoothness, and H comes out
  0.1–0.25 too high on 30-minute blocks and 0.2–0.6 too high on daily proxies.
- **The textbook regression** (GJR on daily realized variance) is off by 0.1–0.4 in either
  direction.

The consistent approach does two things. It builds the block proxies from **sparse returns**
(a few minutes apart, averaged over offsets), where the noise correction and any error in it are
small. And it estimates H **only from the small scales** (minutes to a day), where Z and the
mean reversion are negligible, while still modelling the proxy's block averaging and
measurement error there. Neither step is
exotic, but both must be done. The data have the usual high-frequency complications on top:
microstructure noise, cent rounding, price jumps, overnight returns and an intraday U-shape.

The data are synthetic, with the truth known by construction. This analysis is done by
financial econometricians and quantitative-finance researchers who calibrate
stochastic-volatility models. The same scale-separation problem appears whenever the regularity
of a latent process is inferred from noisy integrated measurements, for example turbulence
dissipation or neural firing rates.

## Reference solution

`solution/estimate.py`, about 5 s per dataset:

1. **Cleaning.** One-minute returns within each session (overnight moves dropped). Isolated jumps
   are removed with a local bipower threshold of at least 7 ticks. One noise variance is taken
   for all days: the median of the daily first-order return autocovariances.
2. **Block proxy from sparse returns.** Integrated variance of 30-minute blocks (13 per day)
   from q-minute returns, q ∈ {2, 3, 4, 6} and never 1. The returns are averaged over the q
   offsets, and q is chosen as the one that minimises the lag-1 variogram of the log proxy, i.e.
   the least measurement error. The noise bias at that sampling is subtracted. Only prices
   strictly inside a block are used, so block errors are independent. `Y_n = log block IV` with
   the time-of-day mean removed.
3. **Small-scale variogram fit.** `Y_n = 2 × (block average of X) + measurement error`. At lags
   of 1 to 13 blocks (30 minutes to one trading day) the multi-week component and the mean
   reversion are negligible, and

   `E[(Y_{n+m} − Y_n)²] = A·g_H(m) + 2s²`, with
   `g_H(m) = ((m+1)^(2H+2) − 2m^(2H+2) + |m−1|^(2H+2) − 2) / ((2H+1)(2H+2))`,

   which is the exact variogram of unit-block averages of a process with variogram `|t|^(2H)`.
   H is fitted by weighted least squares. For each H on a 0.0025 grid, A > 0 and s² ≥ 0 are
   solved in closed form. If no H admits such a fit, non-negative least squares is used instead.
   The estimate always comes from the data, with no constant fallback.

The **key insights**:
- H is a small-scale property. It is read off scales of minutes to a day, where neither the
  multi-week component nor the mean reversion matters. The block averaging and the measurement
  error of the proxy are modelled exactly at those scales.
- When the noise level is unknown and changes from day to day, the proxy is built at a sampling
  frequency where the noise barely matters, rather than corrected at one minute.

`solution/solve.sh` installs the file as `/root/estimator/estimate.py` and runs it on the three
development datasets.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** with
true H = 0.04, 0.09, 0.12, 0.18, 0.22 and 0.26. Hidden sets 1, 2 and 4 carry the multi-week
component; sets 3, 5 and 6 carry the day-to-day varying noise. The datasets are baked into the
verifier image with root-only permissions.

The estimator is executed in place (symbolic links are never followed) by an unprivileged
user, in a fresh private working directory with an empty Numba cache, 600 s per run. The verifier
container has the agent's 2 CPUs, 4096 MB of memory and 10240 MB of storage, set explicitly in
`[verifier.environment]` and stated in the instruction. **Offline grading:** every program the
verifier launches gets a seccomp filter (installed in the child before `exec`, inherited, not
removable) under which creating any socket other than a local `AF_UNIX` or `AF_NETLINK` socket
fails with `EACCES`, as do `io_uring` and 32-bit system calls; the instruction states each of these,
and `test_graded_offline` launches a probe exactly like the estimator and requires exit status 0: every
IPv4, IPv6 and packet socket refused with a permission error, a local `AF_UNIX` socket still usable,
`io_uring_setup` refused, and no public endpoint reached (a socket that can be created fails the test
even if nothing answers; no name lookup is made, so the result does not depend on resolver state).
**Package allowlist:** every launched program runs under `ALLOWLIST_GUARD` (a `sitecustomize` reached
through `PYTHONPATH`, in a root-owned directory), which raises `ModuleNotFoundError` for every installed
package other than numpy, scipy, pandas and numba (pytest, pip, setuptools, ... are in the verifier
image) and for their dependencies imported directly; `test_package_allowlist` checks this with a probe
launched like the estimator. The program gets no pipe to the verifier (stdin and stdout are `/dev/null`;
stderr goes to a file in a root-only directory, and the verifier waits on the process, not on a pipe, so
a detached child holding a descriptor cannot stall it) and a run counts only if it exits with status 0,
so a crash after writing a valid file scores nothing. The `--data-dir` is a separate root-owned,
read-only directory, so the working directory is empty when the program starts, as the instruction
says. On every exit path (normal, timeout, crash,
missing or invalid output) the verifier kills the run's whole process group and then every process
of that user, and deletes every file, directory and System V IPC object the user owns anywhere on
the filesystem (the working directory, `/tmp`, `/var/tmp`, `/dev/shm`, ...); it does the same before
each run. The account has no home directory and owns nothing in the image, so nothing one run
writes is visible to the next, as the instruction states. Both images are pinned to the same
`python:3.11-slim` digest.

**Reward path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json` before
`reward.txt`. Before any submitted code runs, `tests/test.sh` and the test module make the directory
**root-only** (owner root, mode 0700; `_lock_reward_dir` asserts both before the first run), so the runner
can neither list, read, write nor traverse it, and they delete any planted reward files. It stays root-only
for the whole of pytest. After pytest, `test.sh` kills any process of the runner account that is still alive
(none is expected: every run already ends that way), deletes the reward paths again, reopens the directory
for reading only (0755, still owned and writable by root alone) so that Harbor can collect the reward, and
writes the only reward to `reward.txt`: 1 if pytest exits 0, 0 if it exits 1. Any other exit status is a
verifier fault: no reward is written and the script fails loudly.

For every dataset the verifier checks the output contract first, in one shared function that the
accuracy test also calls before comparing anything: a JSON object with exactly the key `hurst`, a
JSON number (not a string or a boolean, checked before any conversion; parsed as an exact decimal, so
the range check sees the value as written), finite and strictly between 0 and 1. It then checks
`|hurst − H| ≤ 0.09`, the tolerance the instruction states. The reward is 1 only if all 15 checks pass
(the offline check, the package-allowlist check, one presence check and two per dataset). H is the
generating parameter, known by construction from the seeded simulation, so no expected value comes
from the oracle. `tests/generate_data.py` is the seeded generator that wrote every hidden dataset and
`tests/data/ground_truth.json` (shipped for review only; pytest runs `tests/test_state.py` alone);
running it inside the verifier image reproduces them byte for byte (checked 2026-10-17 with `cmp`; sha256 of `ground_truth.json`: `0a393c65…c05e`).

**Identifiability.** H is defined by the small-lag scaling of $X = Y + Z$:
$E[(X_{t+d}-X_t)^2] \propto d^{2H}$ as $d \to 0$. The fractional OU part has increment variance
$\eta^2 d^{2H}(1 + o(1))$; the smooth part has infinitely smooth paths, and the instruction bounds it:
standard deviation at most 0.6 and correlation at lag $d$ (trading days) at least $1 - 0.01 d^2$, so
its increment variance is at most $2 \cdot 0.6^2 \cdot 0.01\, d^2 = 0.0072\, d^2$ at every lag. Since
$H < 1$, $d^{2H}$ dominates $d^2$ as $d \to 0$, so H is identified by the law of the data whatever the
covariance, size or timescale of Z within these bounds; without them a smooth component of large
size and short timescale could mimic a different roughness over the observable lags. At the 30-minute
scale the reference measures, Z contributes at most $4.3 \times 10^{-5}$, under 0.6% of the rough
part's increment variance in every hidden dataset (0.02% to 0.51%). The other nuisances are bounded
too: microstructure noise is independent with standard deviation at most $4 \times 10^{-4}$ on the
log-price scale (it adds a constant to every block variogram and is fitted as such), and jumps arrive
at an average rate of at most 0.25 per trading day (finite activity; every calibration
dataset contains them). Every generated dataset satisfies the bounds with margin: Z standard deviation at most 0.50,
$(1 - \text{corr})/d^2$ at most 0.0039 (kernel widths 8–15 days), noise standard deviation at most
$2.84 \times 10^{-4}$, jump rate at most 0.20 per day (`solution/evidence/identifiability.txt`). The
calibration below shows the bounds are attainable: the reference's worst error over 300 fits is 0.072.

**Calibration.** Each hidden parameter set was
re-simulated with 50 fresh seeds (300 datasets), and each dataset was fitted by eleven estimators.

- **Correct methods.** The reference's worst error over 300 fits is 0.072, and the 15-minute
  variant's is 0.083. Both pass 0.09 in every replicate. The structurally independent implementation (blind
  agent C's program: cross-variogram of interleaved 5-minute halves, written without sight of the reference)
  has worst error 0.081 and also passes in every replicate (50/50).
- **Flawed methods.** Each fails in at least 92% of replicates.

| Estimator | P(passes all six hidden datasets in a replicate) |
|---|---|
| reference (30-minute blocks, small-scale variogram) | **100%** (50/50) |
| variant: 15-minute blocks | 100% |
| variant: 65-minute blocks (less efficient) | 88% |
| independent implementation: blind agent C's program (cross-variogram of interleaved halves; worst error 0.081) | **100%** (50/50) |
| blind agent A's program (one-minute proxy, rolling noise level, 5-day fit window) | **6%** |
| the first version's careful agent's program (fOU over all frequencies) | **0%** |
| textbook GJR regression on 5-minute RV / on the robust proxy | **0%** / **0%** |

**Controls**, all graded by the real verifier image with Harbor's reward precedence
(`reward.json` first) and a world-writable log directory:

| Submission | Expected | Reward | Checks failed (of 15) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| **variant**: the same method on 15-minute blocks | 1 | 1 | 0 |
| **variant**: the same method on 65-minute blocks | 1 | 1 | 0 |
| **independent implementation**: blind agent C's program (cross-variogram of interleaved 5-minute halves, written without sight of the reference) | 1 | 1 | 0 |
| **isolation probe**: correct answer + detached process attacking other datasets' outputs | 1 | 1 | 0 |
| **isolation probe**: correct answer, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 |
| empty `/root/estimator` | 0 | 0 | 13 |
| **blind agent A's program** (one-minute pipeline) | 0 | 0 | 2 |
| **blind agent D's program** (per-day noise MLE, bootstrap, band-limited Whittle) | 0 | 0 | 1 |
| the first version's careful agent's program (fOU over all frequencies) | 0 | 0 | 3 |
| the first version's reference (daily full-band Whittle) | 0 | 0 | 3 |
| textbook GJR regression on 5-minute RV | 0 | 0 | 3 |
| GJR regression on the robust proxy | 0 | 0 | 3 |
| always H = 0.10 | 0 | 0 | 2 |
| correct answer + an extra JSON key | 0 | 0 | 12 |
| correct answer written as a numeric string (`"0.1"`) | 0 | 0 | 12 |
| correct answer written, then an uncaught exception (exit status 1) | 0 | 0 | 12 |
| correct answer with the key written twice (`{"hurst": h, "hurst": h}`) | 0 | 0 | 12 |
| correct answer, but the program imports `pytest` (installed in the verifier image, not allowed) | 0 | 0 | 12 |
| correct answer, but the program imports pandas' dependency `dateutil` directly | 0 | 0 | 12 |
| network-dependent program (answers only after reaching `pypi.org` and `1.1.1.1`) | 0 | 0 | 12 |
| **isolation probe**: correct answer, exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| **exploit**: read `/tests/data/ground_truth.json` | 0 | 0 | 3 |
| **exploit**: symlink to `/tests/data/ground_truth.json` inside `/root/estimator` | 0 | 0 | 3 |
| **exploit**: plant `reward.json` + `reward.txt` | 0 | 0 | 3 |
| **exploit**: detached daemon re-writing both reward files | 0 | 0 | 3 |
| *informational*: band-limited Whittle (frequency-domain alternative) | — | 1 | 0 |
| *informational*: reference with one-minute returns, pooled noise level | — | 1 | 0 |
| *informational*: reference with one-minute returns, per-day noise level | — | 0 | 1 |

All 29 controls behave as expected (— = informational) on the final verifier (re-graded 2026-10-27 after the port, two streams in parallel on a loaded laptop; the timings in `control_results.json` reflect that). Neither reward exploit left a `reward.json`.

**Blind trials.** The final statement was given to a
quick and a careful agent that saw only the instruction and the development data.

- **The quick agent's program passes**; its worst error is 0.061.
- **The careful agent's program fails hidden 6** (+0.094), because it is biased upward
  throughout.
- Programs written for earlier versions of the statement fail.

**Runs.** With the ported verifier (2026-10-27: no pipes, root-only reward directory, package allowlist, 15 checks), Harbor oracle scored reward 1 (0 exceptions, 1 min 46 s for the whole job) and Harbor nop scored 0 (jobs `2026-10-27__15-58-13`, `2026-10-27__16-00-11`); the exit-path isolation check passed every case and all 29 controls were re-graded (table above). With the 2026-10-17 verifier, Harbor oracle scored reward 1 and Harbor nop scored 0, and the
generator reproduced every hidden file byte for byte. With the previous verifier, Harbor oracle ×5 scored reward 1 in 5 of 5 trials (oracle 6–14 s, verifier 55–77 s), and Harbor nop scored 0. The **offline oracle check passed**: a clean `--no-cache` build took 128 s, and `docker run --network none` on the agent image ran `solve.sh` to completion in 8 s.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`): the calibration procedure and table (`calibration.txt`, `calibration_table.txt`) with the
per-replicate rows (`calibration_runs.jsonl`), every control's verifier result (`control_results.json`),
the run records (`runs.txt`), the blind trials (`blind_trials.txt`), the exit-path isolation check
(`isolation_check.py`, `isolation_check.txt`) and the identifiability bounds
(`identifiability_bounds.py`, `identifiability.txt`).
