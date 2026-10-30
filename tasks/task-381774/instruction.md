The development data is available in `/root/data/dataset_1`, `/root/data/dataset_2`, and `/root/data/dataset_3`. Each dataset contains fifteen years of data, covering 3,780 consecutive trading days for a single asset. There is no ground truth provided with these development datasets.

Each dataset contains a gzip-compressed `prices.csv.gz` file with three columns: `day`, `minute`, and `price`. `day` is the trading-day index from 0 through 3779. `minute` runs from 0 through 390, measured from the 09:30 market open to the 16:00 close, giving 391 prices per trading day. `price` is the traded price in dollars, rounded to the nearest cent.

Time is measured in trading days, and the volatility clock runs only during market hours. Within each trading day, the efficient log price is a continuous process with spot volatility $ \sigma_t $, together with price jumps that occur at an average rate of at most 0.25 per trading day. The price can also move between one day's close and the following day's open, but overnight movement is not part of the volatility.

The spot volatility is defined as:

$$
\sigma_t = c \cdot s(\text{time of day}) \cdot \exp(X_t)
$$

Here, $ c $ is a constant, and $ s $ is a deterministic intraday pattern that is the same on every trading day.

The log-volatility factor is written as $ X = Y + Z $, where $ Y $ is a fractional Ornstein–Uhlenbeck process:

$$
dY_t = -\kappa \, Y_t \, dt + \eta \, dW^H_t
$$

Here, $ W^H $ is a fractional Brownian motion with Hurst exponent $ H $, while $ \kappa > 0 $ and $ \eta > 0 $ are unknown. The second component, $ Z $, is an independent stationary Gaussian process with infinitely smooth paths. Its standard deviation is at most 0.6, and for every lag of $ d $ trading days the correlation between its values $ d $ days apart is at least $ 1 - 0.01 d^2 $; beyond that, its covariance structure, magnitude, and timescale are unknown and may differ across datasets, and its contribution may be negligible. The parameter to estimate is $ H $, the small-scale roughness exponent of the log-volatility. As the time increment $ d $ approaches zero, the increment variance of $ X $ follows $ E[(X_{t+d} - X_t)^2] $ proportional to $ d^{2H} $. The value of $ H $ is strictly between 0 and 1.

The recorded prices are the efficient prices with independent microstructure noise added, whose standard deviation on the log-price scale is at most $ 4 \times 10^{-4} $ on every trading day, and the resulting prices are rounded to the nearest cent. The amount of microstructure noise varies across trading days, with its variance allowed to change from one day to another.

Your implementation should be placed at `/root/estimator/estimate.py`. Any helper files you need may also be placed under `/root/estimator/`; the complete `/root/estimator/` directory will be collected.

The program must be runnable with:

`python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`

The supplied `<DIR>` contains `prices.csv.gz` in the format described above.

The output must be a JSON object with exactly one key:

* `hurst`: a numeric estimate of $ H $, given as a JSON number strictly between 0 and 1.

The program must handle six additional datasets from the same data family and format, each also covering 3,780 trading days of one-minute prices, with different underlying parameters.

Each run, one per additional dataset, must finish within 600 seconds wall-clock using at most 2 CPUs, 4096 MB of memory and 10240 MB of disk storage. Runs have no network access, use an unprivileged user, and start with an empty working directory, which is also `$HOME`, and an empty Numba cache. In every run, `socket()` fails with the permission error `EACCES` (`PermissionError` in Python) for every address family other than the local `AF_UNIX` and `AF_NETLINK`, and so do `io_uring_setup()` and every 32-bit system call (`i386`). The program must not rely on processes or files persisting between runs: after each run, all of its processes are stopped and every file it created, in the working directory, in `/tmp` or anywhere else, is deleted before the next run. The program must exit with status 0 on each run. Use only Python 3.11's standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0`. Packages installed during development will not be available in these runs.

The `/root/estimator/` directory and the supplied `--data-dir` folder are read-only during each run. Temporary or cache files may be written in the working directory (`$HOME`), in `/tmp` or anywhere else the unprivileged user can write.

On each additional dataset, the absolute difference between the submitted `hurst` value and the true $ H $ must be at most 0.09. The deliverable must meet every listed bound on each of the six additional datasets; meeting only some bounds does not satisfy the task.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
