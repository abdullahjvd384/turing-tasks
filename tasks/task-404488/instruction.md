# Audience-Specific Call Salience in Three-Species Response Cascades

An autonomous acoustic recorder with an automated species classifier logged the calls of three animal species for 30 consecutive days. Three development recordings are in `/root/data/dataset_1`, `/root/data/dataset_2`, and `/root/data/dataset_3`; no ground truth comes with them.

## Files

`calls.csv` (for example, `/root/data/dataset_1/calls.csv`) lists one detected call per row in columns `time` and `species`: the onset in seconds after 00:00 of the first day, sorted and rounded to the millisecond, and the species label 0, 1, or 2. `record.csv` (for example, `/root/data/dataset_1/record.csv`) holds the `start` and `end` of the continuous recording on that clock. Every call between `start` and `end` is detected, and nothing that happened before `start` affects the recording.

## Response cascades

A call is either exogenous (not caused by any call), co-evoked (caused by the stimulus of an exogenous call), or a response to one earlier call. Each call carries a pair of unrecorded saliences $ (x, y) $. A call of species $ j $ made at time $ t_0 $ with pair $ (x, y) $ raises the response intensity of species $ i $ at times $ t > t_0 $ by

$$
\kappa_{ij} \, A[i][j] \, g_{ij}(t - t_0), \qquad \kappa_{ij} = x \text{ if } i = j, \quad \kappa_{ij} = y \text{ if } i \ne j .
$$

So $ x $ sets how strongly the call engages its own species (for example, a rival answering a territorial song) and $ y $ how strongly it engages the other two species (for example, members of a mixed-species group answering an alarm or contact call). Responses add linearly over all earlier calls. No animal replies at once: a response comes at least $ d_{ij} $ seconds after the call it answers, with $ d_{ij} = 1.2 $ for $ i = j $ and $ d_{ij} = 0.3 $ for $ i \ne j $. For a delay of $ s $ seconds, $ g_{ij}(s) $ is proportional to $ (1 + (s - d_{ij})/c_j)^{-(1+\gamma_j)} $ for $ d_{ij} \le s \le 600 $ and zero otherwise; the unknown $ c_j $ (in seconds) and $ \gamma_j $ depend only on the species $ j $ of the earlier call, with $ 2 \le c_j \le 8 $ and $ 1 \le \gamma_j \le 1.5 $.

Within a dataset the pairs of all calls are independent draws from one joint law on $ [0, 8] \times [0, 8] $ with $ \operatorname{E}[x] = \operatorname{E}[y] = 1 $. Hence $ A[i][j] $ is the mean number of species-$ i $ calls answering one species-$ j $ call directly; rows index the answering species and columns the earlier call's species. The joint law is not given and can differ between datasets; $ x $ and $ y $ may be dependent in either direction or independent. It satisfies $ 0.8 \le \operatorname{Var}(x) \le 2.5 $ and $ 0.8 \le \operatorname{Var}(y) \le 2.5 $. The pair of a call is independent of its species, its cause, its time, the activity levels, and every earlier call, and it does not change the co-evoked calls of its stimulus. For every species $ j $, $ A[j][j] \ge 0.15 $ and $ \sum_{i \ne j} A[i][j] \ge 0.2 $, and the spectral radius of $ A $ is at most 0.75.

## Other causes of calls

Exogenous calls of species $ i $ arrive with intensity $ L_i(t) \, s_i(t) $. The factor $ s_i $ repeats daily, can differ between species and datasets, and its largest value within any 15-minute period is at most 1.5 times its smallest value within that period. The activity level $ L_i $ is a random process of unspecified form that can differ between datasets. It does not react to the calls, the three species' levels are independent of each other, and its law is the same at every time of the recording. Its standard deviation is at most 0.9 times its mean, and $ \operatorname{corr}(L_i(t), L_i(t+u)) \ge 1 - u/1200 $ for every time $ t $ and every lag $ u \ge 0 $ in seconds.

A stimulus that triggers an exogenous call (a predator passing or a sudden noise, for example) may at the same moment trigger further calls of any species. Each such co-evoked call starts between 0.2 and 2 seconds after the exogenous call of its stimulus on the true clock; after rounding to the millisecond a recorded delay can fall up to 1 ms outside that interval. The number of co-evoked calls per stimulus can be zero, and its law, the law of their species, and the law of their delays are unspecified and can differ between datasets. In one dataset, the law of the number does not depend on the species of the exogenous call; given the number, co-evoked species are independent draws from a law that can depend on the species of the exogenous call, and delays are independent draws from one law that does not depend on species. None of these laws depends on the time or the activity levels, and stimuli are independent of each other. Calls are not marked as exogenous, co-evoked, or responses.

## Deliverable

Write `/root/estimator/estimate.py` (helper files may sit next to it; the whole of `/root/estimator/` is collected). It is run as `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>` and must write to `<FILE>` one JSON object with exactly four keys:

- `response_matrix`: a 3×3 list of lists of non-negative numbers, with `response_matrix[i][j]` the estimate of $ A[i][j] $;
- `response_fraction`: three numbers in $ [0, 1] $ in species-label order, the estimated share of that species' recorded calls that are responses;
- `salience_variance`: two non-negative numbers, the estimates of $ \operatorname{Var}(x) $ and $ \operatorname{Var}(y) $ in that order;
- `salience_correlation`: one number in $ [-1, 1] $, the estimate of $ \operatorname{corr}(x, y) $.

The program must handle six additional datasets from the same family, with different parameters, the same format, three species, co-evoked window, salience support, and 30-day recording. Each additional dataset contains between 61,000 and 77,000 calls, at most 1.15 times as many as the largest development dataset. Each run, one per additional dataset, must finish within 600 seconds wall-clock using at most 2 CPUs, 4096 MB of memory and 10240 MB of disk storage. The six runs are made one after another, and no limit applies to their combined time beyond the 600 seconds of each run. Runs have no network access, use an unprivileged user, and start with an empty working directory and Numba cache. In every run, `socket()` fails with the permission error `EACCES` (`PermissionError` in Python) for every address family other than the local `AF_UNIX` and `AF_NETLINK`, and so do `io_uring_setup()` and every 32-bit system call (`i386`). The program must not rely on processes or files persisting between runs: after each run, all of its processes are stopped and every file it created, in the working directory, in `/tmp` or anywhere else, is deleted before the next run. The program must exit with status 0 on each run. `/root/estimator/` and the supplied `--data-dir` are read-only during each run; temporary files can be written to the working directory, which is also `$HOME`, or `/tmp`.

Use only Python 3.11's standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0`. Packages installed during development will not be available in these runs.

## Accuracy

Absolute error must not exceed 0.055 for each `response_matrix` entry, 0.06 for the spectral radius of the output matrix, 0.09 for each `response_fraction` (against the realised share in the additional data), and 0.29 for `salience_correlation`. Relative error (absolute error divided by the true value) must not exceed 0.535 for each `salience_variance` entry. The task is solved only if the deliverable meets every listed bound on each of the six additional datasets; meeting only some bounds does not satisfy the task.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
