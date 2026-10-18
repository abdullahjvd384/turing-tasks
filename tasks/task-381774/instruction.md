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

The recorded prices are the efficient prices with independent microstructure noise added, whose standard deviation on the log-price scale is at most $ 4 \times 10^{-4} $ on every trading day, and the resulting prices are rounded to the nearest cent. The amount of microstructure noise varies across trading days, with its variance allowed to change from one day to another. The data can also contain the price jumps described above.

Your implementation should be placed at `/root/estimator/estimate.py`. Any helper files you need may also be placed under `/root/estimator/`; the complete `/root/estimator/` directory will be collected.

The program must be runnable with:

`python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`

The supplied `<DIR>` contains `prices.csv.gz` in the format described above.

The output must be a JSON object with exactly one key:

* `hurst`: a numeric estimate of $ H $, given as a JSON number strictly between 0 and 1.

The grader will evaluate the program on six hidden datasets from the same data family and format, each also covering 3,780 trading days of one-minute prices, with different underlying parameters.

Each run has a 600-second wall-clock limit, 2 CPUs, 4096 MB of memory and 10240 MB of disk storage, no network access, and runs as an unprivileged user. During grading, creating any socket other than a local `AF_UNIX` or `AF_NETLINK` socket fails with a permission error, and so do `io_uring` and 32-bit system calls. A run counts only if the program exits with status 0. The working directory, which is also `$HOME`, and the Numba cache start empty. After each run, all of its processes are stopped and every file it created, in the working directory, in `/tmp` or anywhere else, is deleted before the next run. Only the Python standard library plus `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0` are available; anything installed during development will not be available during grading.

The program must not depend on files outside `/root/estimator/` and the supplied `--data-dir`. The `/root/estimator/` directory and the supplied `--data-dir` folder are read-only during grading. Temporary or cache files may be written in the working directory (`$HOME`), in `/tmp` or anywhere else the unprivileged user can write.

For each hidden dataset, the absolute difference between the submitted `hurst` value and the true $ H $ must be at most 0.09. The result is pass/fail: every hidden dataset must satisfy this tolerance for the task to pass.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
