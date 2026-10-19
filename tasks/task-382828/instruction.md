Implement an estimator for the latent period between infection by a waterborne pathogen and the appearance of symptoms in nursery plants. Write your own solution in `/root/estimator/estimate.py` and follow the execution and output requirements below.

## Data

Three development outbreaks are provided in `/root/data/nursery_1`, `/root/data/nursery_2`, and `/root/data/nursery_3`. Each involves a plant nursery whose irrigation supply carried a waterborne pathogen. Every plant that was reported diseased was infected while in the nursery. The true latent periods are not provided.

Each outbreak directory contains `reports.csv`, `surveillance.json`, and `nursery.json`. For example, `/root/data/nursery_1/reports.csv` contains columns `plant_id`, `arrival`, `dispatch`, `symptom`, and `report`. `/root/data/nursery_1/surveillance.json` contains `surveillance_start_day` ($ S $), `export_day` ($ T $), and `last_dispatch_day` ($ T_B $). `/root/data/nursery_1/nursery.json` contains `irrigation_start_hour` and `irrigation_end_hour`.

Days are integer-valued, starting at day 0, and day $ d $ represents the interval $ [d, d+1) $. Hour $ h $ of day $ d $ is the time $ d + h/24 $. A plant's stay is $ [\text{arrival}, \text{dispatch}+1) $. Its symptoms appeared during the day recorded in `symptom`, and its disease report was filed on the day recorded in `report`. The recorded values satisfy $ 0 \le \text{arrival} \le \text{dispatch} \le T_B $, $ \text{arrival} \le \text{symptom} \le \text{report} $, and $ S \le \text{report} \le T $. Symptoms may appear before or after dispatch.

## Outbreak and reporting process

Arrival days and stay lengths were planned without regard to the pathogen or whether a plant would be infected. The number of plants arriving each day varies over time and is not provided.

A quarantine order stopped dispatches after day $ T_B $. Plants still in the nursery at that point were destroyed on site and do not appear in any report file.

The pathogen reached plants only through the irrigation water. The nursery irrigated every day from `irrigation_start_hour` to `irrigation_end_hour`, and infection was possible only during irrigation. While a plant was in the nursery, its infection risk at any moment during irrigation equalled the nursery's exposure intensity at that moment, which is unknown, multiplied by a relative risk shared by all plants in that report file. The relative risk of a day is the product of an arrival factor, which depends only on the number of days since arrival (0 on the arrival day), and a dispatch factor, which depends only on the number of days until dispatch (0 on the dispatch day). Both factors equal 1 from 6 days on; their values for 0 to 5 days are unknown and their form is not given. The relative risk is never less than one twentieth of its largest value. A plant's probability of infection is proportional to its total risk over its stay. No plant was infected outside the nursery.

The exposure intensity begins at day 0. Its log-growth rate stays between $ -0.1 $ and $ +0.3 $ per day. Writing $ r(t) $ for the growth rate at day $ t $, $ |r(t) - r(s)| \le 0.15 $ per day whenever $ |t - s| \le 7 $ days.

The latent period from infection to symptoms is independent between plants and independent of infection time and stay length. Its distribution is continuous, its family is unspecified, and it never exceeds 21 days. Its density $ f(x) $, measured per day for a latent period of $ x $ days, is unimodal and satisfies $ |f'(x)| \le 0.2 $ on $ (0,21) $ and $ |f''(x)| \le 0.25 $ on $ [1,20] $.

A disease report is filed a whole number of days after the symptom day. The report delay, $ \text{report} - \text{symptom} $, ranges from 0 to 14 days. Delays are independent between plants and independent of infection, latent period, and stay length. The delay distribution is unspecified and differs between report files.

The surveillance database records only reports filed between its start day $ S $ and export day $ T $, inclusive. A plant appears in a report file if and only if $ S \le \text{report} \le T $. Infected plants whose reports were filed before $ S $ or would be filed after $ T $ are absent from the file.

## Deliverable and execution

Create `/root/estimator/estimate.py`. Helper files may also be placed in `/root/estimator/`, and the entire directory is collected.

Run the estimator using:

`python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`

The supplied data directory contains `reports.csv`, `surveillance.json`, and `nursery.json` in the format described above.

Write exactly one JSON object with the keys `median` and `q95`. Both values must be finite JSON numbers measured in days: the median and 95th percentile of the latent-period distribution. They must satisfy $ 0 < \text{median} < \text{q95} $.

## Grading environment

The solution will be evaluated on six hidden report files, each containing 10,000 to 12,000 plants. The files have different exposure intensities, relative risks, arrival volumes, stay lengths, report-delay distributions, irrigation hours, surveillance start days, and latent-period distributions. Across these files, $ S $ ranges from 12 to 24, $ T $ from 51 to 57, $ T_B $ from 40 to 44, and stays range from 1 to 21 days. Development files contain 1,300 to 1,800 plants.

Each run has a 600-second wall-clock limit, 2 CPUs, 4096 MB of memory and 10240 MB of disk storage. There is no network access. The program runs as an unprivileged user. The working directory, which is also `$HOME`, and the Numba cache start empty.

Creating any socket other than a local `AF_UNIX` or `AF_NETLINK` socket fails with a permission error. The same applies to `io_uring` and 32-bit system calls.

After each run, all processes started by it are stopped and every file it created, whether in the working directory, `/tmp`, or elsewhere, is deleted before the next run. A run counts only if the program exits with status 0.

During grading, `/root/estimator/` and the directory passed through `--data-dir` are read-only. Temporary files may be written in the working directory, in `/tmp` or anywhere else the unprivileged user can write. Use only Python 3.11's standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0`. Packages installed during development will not be available during grading.

## Scoring

For every hidden report file, the absolute median error must be at most 0.30 days and the absolute 95th-percentile error must be at most 0.50 days, measured against the latent-period distribution used to simulate that file. Reward is 1 only if both checks pass on all six files. There is no partial credit.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
