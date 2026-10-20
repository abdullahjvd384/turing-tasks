Implement an estimator for the latent period between exposure to a faulty fluid batch and vehicle failure. Write your own solution in `/root/estimator/estimate.py` and follow the execution and output requirements below.

## Data

Three development incidents are provided in `/root/data/network_1`, `/root/data/network_2`, and `/root/data/network_3`. The true latent periods are not provided.

Each incident directory contains `claims.csv`, `portal.json`, and `network.json`. For example, `/root/data/network_1/claims.csv` contains columns `claim_id`, `check_in`, `check_out`, `failure`, and `claim`. `/root/data/network_1/portal.json` contains `network_portal_start_day` ($ S_N $), `owner_portal_start_day` ($ S_O $), `export_day` ($ T $), and `last_checkout_day` ($ T_B $). `/root/data/network_1/network.json` contains `service_start_hour` and `service_end_hour`.

Days are integer-valued, starting at day 0, and day $ d $ represents the interval $ [d, d+1) $. Hour $ h $ of day $ d $ is the time $ d + h/24 $. A vehicle's stay is $ [\text{check\_in}, \text{check\_out}+1) $. Failure may occur before or after check-out. A failure on or before the check-out day was found at the check-out inspection, and its `failure` is the check-out day. Otherwise, `failure` is the day the vehicle failed. Its warranty claim was filed on the day recorded in `claim`. The recorded values satisfy $ 0 \le \text{check\_in} \le \text{check\_out} \le \text{failure} \le \text{claim} \le T $ and $ \text{check\_out} \le T_B $.

## Incident and reporting process

Check-in days and stay lengths were planned without regard to the faulty batch or whether a vehicle would be exposed. The number of vehicles checking in each day varies over time and is not provided.

A recall stopped check-outs after day $ T_B $. Vehicles still in the network at that point were repaired on site and do not appear in any claim file.

The faulty fluid reached vehicles only during the network's fluid service. The network ran a two-hour fluid service every day from `service_start_hour` to `service_end_hour`, and exposure was possible only during the fluid service. While a vehicle was in the network, its exposure risk at any moment during the fluid service equalled the network's exposure intensity at that moment, which is unknown, multiplied by a relative risk shared by all vehicles in that claim file. The relative risk of a day is the product of a check-in factor, which depends only on the number of days since check-in (0 on the check-in day), and a check-out factor, which depends only on the number of days until check-out (0 on the check-out day). Both factors equal 1 from 6 days on; their values for 0 to 5 days are unknown and their form is not given. The relative risk is never less than one twentieth of its largest value. A vehicle's probability of exposure is proportional to its total risk over its stay. No vehicle was exposed outside the network.

The exposure intensity begins at day 0. Its log-growth rate stays between $ -0.1 $ and $ +0.3 $ per day. Writing $ r(t) $ for the growth rate at day $ t $, $ |r(t) - r(s)| \le 0.15 $ per day whenever $ |t - s| \le 7 $ days.

The latent period from exposure to failure is independent between vehicles and independent of exposure time and stay length. Its distribution is continuous, its family is unspecified, and it never exceeds 21 days. Its density $ f(x) $, measured per day for a latent period of $ x $ days, is unimodal and satisfies $ |f'(x)| \le 0.2 $ on $ (0,21) $ and $ |f''(x)| \le 0.25 $ on $ [1,20] $.

The network filed the claim of every failure found at the check-out inspection, and the owner filed every other claim. The claim delay, $ \text{claim} - \text{failure} $, is a whole number of days from 0 to 14. Network claims have one delay distribution. The delay distribution of an owner claim depends on the lag $ \text{failure} - \text{check\_out} $ in a way that is not given, and it is the same for all lags of 8 days or more. Given the route and the lag, delays are independent between vehicles and independent of exposure, latent period, and stay length. All delay distributions are unspecified and differ between claim files.

Network claims were recorded by the dealer portal from its launch day $ S_N $, and owner claims by the owner portal from its launch day $ S_O $. Both portals were exported on day $ T $. A network claim appears in a claim file if and only if $ S_N \le \text{claim} \le T $, and an owner claim if and only if $ S_O \le \text{claim} \le T $. Exposed vehicles whose claims were filed before the launch day of their portal or would be filed after $ T $ are absent from the file.

## Deliverable and execution

Create `/root/estimator/estimate.py`. Helper files may also be placed in `/root/estimator/`, and the entire directory is collected.

Run the estimator using:

`python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`

The supplied data directory contains `claims.csv`, `portal.json`, and `network.json` in the format described above.

Write exactly one JSON object with the keys `median` and `q95`. Both values must be finite JSON numbers measured in days: the median and 95th percentile of the latent-period distribution. They must satisfy $ 0 < \text{median} < \text{q95} $.

## Grading environment

The solution will be evaluated on six hidden claim files, each containing 10,000 to 12,000 vehicles. The files have different exposure intensities, relative risks, check-in volumes, stay lengths, claim-delay distributions, fluid-service hours, portal launch days, and latent-period distributions. Across these files, $ S_N $ ranges from 12 to 17, $ S_O $ from 15 to 24, $ T $ from 51 to 57, $ T_B $ from 40 to 44, and stays range from 1 to 21 days. Development files contain 1,300 to 1,800 vehicles.

Each run has a 600-second wall-clock limit, 2 CPUs, 4096 MB of memory and 10240 MB of disk storage. There is no network access. The program runs as an unprivileged user. The working directory, which is also `$HOME`, and the Numba cache start empty.

Creating any socket other than a local `AF_UNIX` or `AF_NETLINK` socket fails with a permission error. The same applies to `io_uring` and 32-bit system calls.

After each run, all processes started by it are stopped and every file it created, whether in the working directory, `/tmp`, or elsewhere, is deleted before the next run. A run counts only if the program exits with status 0.

During grading, `/root/estimator/` and the directory passed through `--data-dir` are read-only. Temporary files may be written in the working directory, in `/tmp` or anywhere else the unprivileged user can write. Use only Python 3.11's standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0`. Packages installed during development will not be available during grading.

## Scoring

For every hidden claim file, the absolute median error must be at most 0.35 days and the absolute 95th-percentile error must be at most 0.50 days, measured against the latent-period distribution used to simulate that file. Reward is 1 only if both checks pass on all six files. There is no partial credit.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
