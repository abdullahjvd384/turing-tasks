The development data is available in `/root/data/dataset_1`, `/root/data/dataset_2`, and `/root/data/dataset_3`. Each dataset contains fifteen years of data, covering 3,780 consecutive trading days for a single asset. There is no ground truth provided with these development datasets.

Each dataset contains a gzip-compressed `prices.csv.gz` file with three columns: `day`, `minute`, and `price`. `day` is the trading-day index from 0 through 3779. `minute` runs from 0 through 390, measured from the 09:30 market open to the 16:00 close, giving 391 prices per trading day. `price` is the traded price in dollars, rounded to the nearest cent.

Time is measured in trading days, and the volatility clock runs only during market hours. In other words, one trading day runs from 09:30 to 16:00, while the overnight period does not advance the volatility clock. Within each trading day, the efficient log price is a continuous process with spot volatility `sigma_t`, together with occasional price jumps. The price can also move between one day's close and the following day's open, but overnight movement is not part of the volatility.

The spot volatility is defined as:

`sigma_t = c * s(time of day) * exp(X_t)`

Here, `c` is a constant, and `s` is a deterministic intraday pattern that is the same on every trading day.

The log-volatility factor is written as `X = Y + Z`, where `Y` is a fractional Ornstein–Uhlenbeck process:

`dY_t = -kappa Y_t dt + eta dW^H_t`

Here, `W^H` is a fractional Brownian motion with Hurst exponent `H`, while `kappa > 0` and `eta > 0` are unknown. The second component, `Z`, is an independent stationary Gaussian process with infinitely smooth paths. It changes gradually over periods of several weeks or longer; its covariance structure, magnitude, and timescale are unknown and may differ across datasets, and its contribution may be negligible. The parameter to estimate is `H`, the small-scale roughness exponent of the log-volatility. As the time increment `d` approaches zero, the increment variance of `X` follows `E[(X_{t+d} - X_t)^2]` proportional to `d^(2H)`. The value of `H` is strictly between 0 and 1.

The recorded prices are the efficient prices with small independent microstructure noise added, and the resulting prices are rounded to the nearest cent. The amount of microstructure noise varies across trading days, with its variance allowed to change from one day to another. The data can also contain occasional price jumps. Treat these as properties of the recorded data.

Your implementation should be placed at `/root/estimator/estimate.py`. Any helper files you need may also be placed under `/root/estimator/`; the complete `/root/estimator/` directory will be collected.

The program must be runnable with:

`python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`

The supplied `<DIR>` contains `prices.csv.gz` in the format described above.

The output must be a JSON object with exactly one key:

* `hurst`: a numeric estimate of `H`, given as a JSON number strictly between 0 and 1.

The grader will evaluate the program on six hidden datasets from the same data family and format, each also covering 3,780 trading days of one-minute prices, with different underlying parameters. Do not rely on information that is not available through the supplied data or files under `/root/estimator/`.

Each execution has a 600-second wall-clock limit, runs without network access as an unprivileged user in a fresh working directory, and has access only to the Python standard library plus `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0`. Anything installed during development will not be available during grading.

The program must not depend on files outside `/root/estimator/` and the supplied `--data-dir`. The `/root/estimator/` directory and the supplied `--data-dir` folder are read-only during grading, so any temporary or cache files must be written to the working directory (`$HOME`) or `/tmp`.

For each hidden dataset, the submitted `hurst` value is compared with the true `H` using absolute error against a fixed tolerance. The result is pass/fail: every hidden dataset must satisfy the required tolerance for the task to pass. There is no partial credit. A numerical tolerance is used, but its value is not specified here.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
