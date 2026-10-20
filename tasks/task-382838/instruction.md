# Spoilage Latency Estimation from Cold-Store Reports

Implement an estimator for the latent period between contamination of a lot and the start of spoilage. Write your solution in `/root/estimator/estimate.py` and follow the requirements below.

## Data

Three development incidents are provided in `/root/data/store_1`, `/root/data/store_2`, and `/root/data/store_3`. The true latent periods are not provided.

Each directory contains `reports.csv` and `store.json`. For example, `/root/data/store_1/reports.csv` contains the columns `report_id`, `intake`, `dispatch`, `spoilage`, and `report`. The `/root/data/store_1/store.json` file contains `first_report_day` ($ S $), `data_cutoff_day` ($ T $), `last_dispatch_day` ($ T_B $), `washdown_start_hour`, and `washdown_end_hour`.

Days are integers starting at day 0, with day $ d $ representing $ [d,d+1) $. Hour $ h $ of day $ d $ is the time $ d + h/24 $. A lot's stay is $ [\text{intake}, \text{dispatch}+1) $. The `spoilage` value records the day spoilage began, and `report` records the day the spoilage report was filed. Recorded values satisfy $ 0 \le \text{intake} \le \text{dispatch} \le T_B $, $ \text{intake} \le \text{spoilage} \le \text{report} $, and $ S \le \text{report} \le T $. Spoilage may begin before or after dispatch.

## Incident and reporting process

Intake days and dwell times were planned without regard to contamination or whether a lot would become contaminated. The number of lots arriving each day varies over time and is not provided.

Dispatches stopped after day $ T_B $ when a recall took place. Lots still at the store then were handled on site and do not appear in any report file.

Contamination reached lots only during the store's daily wet washdown. The store ran the washdown every day from `washdown_start_hour` to `washdown_end_hour`, either from 02:00 to 04:00 or from 20:00 to 22:00, and contamination was possible only during the washdown. While a lot was at the store, its contamination risk at any moment during the washdown equalled the store's contamination intensity at that moment, which is unknown, multiplied by a relative risk shared by all lots in that report file. The relative risk of a day is the product of an intake factor, which depends only on the number of days since intake (0 on the intake day), and a dispatch factor, which depends only on the number of days until dispatch (0 on the dispatch day). Both factors equal 1 from 6 days on; their values for 0 to 5 days are unknown and their form is not given. The relative risk is never less than one twentieth of its largest value. A lot's probability of contamination is proportional to its total risk over its stay. No lot was contaminated outside the store.

The contamination intensity begins at day 0. Its log-growth rate $ r(t) $ stays between $ -0.1 $ and $ +0.3 $ per day, and $ |r(t) - r(s)| \le 0.15 $ whenever $ |t - s| \le 7 $ days.

The latent period from contamination to spoilage is independent between lots and of contamination time and dwell time. Its distribution is continuous, its family is unspecified, and it never exceeds 21 days. Its density $ f(x) $, measured per day for a latent period of $ x $ days, is unimodal and satisfies $ |f'(x)| \le 0.2 $ on $ (0,21) $ and $ |f''(x)| \le 0.25 $ on $ [1,20] $.

A report is filed a whole number of days after the spoilage day. The delay $ \text{report} - \text{spoilage} $ ranges from 0 to 14 days. If spoilage began on or before the lot's dispatch day, the store's staff filed the report; otherwise, the customer who received the lot filed it. Each route has its own unspecified delay distribution, and the distributions may differ between routes and between report files. Given the route, delays are independent across lots and independent of contamination, latent period, and dwell time.

The report file contains a contaminated lot if and only if its report day falls between $ S $ and $ T $, inclusive. Lots with reports filed before $ S $ or reports that would be filed after $ T $ are missing, even if their spoilage day falls between $ S $ and $ T $.

## Deliverable and execution

Create `/root/estimator/estimate.py`. Helper files may also be placed in `/root/estimator/`, and the entire directory is collected.

Run the estimator using:

`python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`

The supplied data directory contains `reports.csv` and `store.json` in the format described above.

Write exactly one JSON object with exactly two keys, `median` and `q95`. Both values must be finite JSON numbers measured in days: the median and 95th percentile of the latent-period distribution. They must satisfy $ 0 < \text{median} < \text{q95} $.

## Grading environment

The solution will be evaluated on six hidden report files, each containing 10,000 to 12,000 reports. The files differ in contamination intensities, relative risks, intake volumes, dwell times, report delays, washdown hours, first report days, and latent-period distributions. Across these files, $ S $ ranges from 12 to 23, $ T $ from 51 to 57, $ T_B $ from 40 to 44, and dwell times range from 1 to 21 days. Development files contain 1,300 to 1,800 reports.

Each run has a 600-second wall-clock limit, 2 CPUs, 4096 MB of memory and 10240 MB of disk storage. There is no network access. The program runs as an unprivileged user. The working directory, which is also `$HOME`, and the Numba cache start empty.

During grading, creating any socket other than a local `AF_UNIX` or `AF_NETLINK` socket fails with a permission error. The same applies to `io_uring` and 32-bit system calls.

After each run, all processes started by it are stopped and every file it created, whether in the working directory, `/tmp`, or elsewhere, is deleted before the next run. A run counts only if the program exits with status 0.

During grading, `/root/estimator/` and the directory passed through `--data-dir` are read-only. Temporary files may be written in the working directory, in `/tmp` or anywhere else the unprivileged user can write. Use only Python 3.11's standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0`. Packages installed during development will not be available during grading.

## Scoring

For every hidden report file, the absolute error must be at most 0.30 days for `median` and 0.50 days for `q95`, measured against the latent-period distribution used to simulate that file. Reward is 1 only if both checks pass on all six files. There is no partial credit.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
