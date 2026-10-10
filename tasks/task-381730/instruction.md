The development data is available in `/root/data/dataset_1`, `/root/data/dataset_2`, and `/root/data/dataset_3`. Each directory contains order-flow event data for three related instruments across 20 trading sessions. There is no ground truth in these development datasets.

The `events.csv` file (for example `/root/data/dataset_1/events.csv`) contains `time` and `instrument`. `time` is measured in seconds from 00:00 on the first day, has millisecond resolution, and is sorted in ascending order. `instrument` is an integer label from 0 to 2. The `sessions.csv` file (for example `/root/data/dataset_1/sessions.csv`) contains `session`, `open`, and `close`, all using the same seconds-based clock. The `outages.csv` file (for example `/root/data/dataset_1/outages.csv`) contains `start` and `end` times for recording outages occurring within sessions.

The data should be treated as a three-type linear multivariate Hawkes process. For an event of instrument $ j $, the triggering kernel for instrument $ i $ is $ A[i][j] \, g_j(s) $, where $ s $ is the time in seconds since the triggering event and $ g_j $ is a probability density of the reaction delay. The density depends only on the triggering instrument and is a power law truncated at 600 seconds: $ g_j(s) $ is proportional to $ (1 + s / c_j)^{-(1 + \gamma_j)} $ for $ 0 \le s \le 600 $ and is zero beyond, with unknown parameters $ c_j > 0 $ (in seconds) and $ \gamma_j > 0 $. Every triggered event therefore occurs within 10 minutes of the event that triggered it. Thus, $ A[i][j] $ is the expected number of instrument-$ i $ events directly triggered by one instrument-$ j $ event; rows represent the triggered instrument and columns represent the triggering instrument.

The intensity is zero outside trading sessions. Events do not trigger events across an overnight gap. The background arrival rate does not depend on previous events. It is the product of a time-of-day shape and an activity level. Within a dataset, the shape is the same in every session, although it may differ between instruments and between datasets, and it is smooth: it has no features shorter than about an hour, although it can change by up to about a factor of 2 within the first or the last hour of a session. The activity level for each instrument changes randomly throughout each trading session, following an unspecified pattern. It is independent of event arrivals, other instruments, and other sessions, while its statistical behaviour remains consistent across all instruments and sessions within a dataset.

Recording outages do not stop the underlying process. Events may occur during an outage and may trigger subsequent events, but events occurring while recording is unavailable are simply not present in the observed data.

Your implementation should be placed at `/root/estimator/estimate.py`. Any helper files needed by the program may also be placed under `/root/estimator/`; the entire directory will be collected.

The program must be runnable as:

`python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`

Here, `<DIR>` contains `events.csv`, `sessions.csv`, and `outages.csv` in the format described above. The program must write a single JSON object containing exactly these keys:

* `branching_matrix`: a 3×3 list of lists of non-negative floats. `branching_matrix[i][j]` must represent the expected number of instrument-$ i $ events directly triggered by one instrument-$ j $ event.
* `endogenous_fraction`: three floats, in instrument label order, each between 0 and 1. For each instrument, this is the share of its recorded events that were triggered by an earlier event of any instrument, including triggering events that were themselves not recorded, rather than being background arrivals.

The program is graded on six hidden datasets that come from the same general data family as the development data but with different parameters. They use the same format and session times, with three instruments and 20 sessions. Do not rely on any information beyond the supplied data and files available inside `/root/estimator/` and the supplied `--data-dir`.

The program must run without network access and as an unprivileged user in a fresh working directory. At grading time, only the Python standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0` are available. Do not depend on packages that are not listed here, or on anything installed during development. At grading time, each run of the program (one per hidden dataset) has a 600-second wall-clock limit, 2 CPUs and 4 GB of memory, and starts with an empty working directory and an empty Numba cache; nothing is kept between runs. A hidden dataset holds between about 18,000 and 34,000 recorded events, up to about 1.5 times as many as the largest development dataset. During grading, `/root/estimator/` and the `--data-dir` directory are read-only for the program, so any temporary or cache files must be written to the working directory (which is also `$HOME`) or to `/tmp`, not next to `estimate.py`.

The grader checks every entry of the branching matrix, the spectral radius, and each endogenous fraction using absolute error. The allowed errors are 0.10 for each matrix entry, 0.07 for the spectral radius, and 0.10 for each endogenous fraction. The task passes only if every check succeeds on all hidden datasets; partial credit is not awarded.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
