# Task brief

Development data: three rain-gauge records in `/root/data/gauge_1`, `/root/data/gauge_2` and `/root/data/gauge_3`. Each is one gauge's hourly record reduced to its wet hours (hours with rain), in time order, with the dry hours removed; time stamps are not provided. No ground truth is provided for them.

Each directory holds `depths.csv` (for example `/root/data/gauge_1/depths.csv`) with the columns `interval` (1, 2, ... in time order) and `depth_mm` (the hour's rainfall depth in mm, a positive number).

Model of the data. The depth of wet hour $ t $ is $ x_t = s_t W_t $. The $ W_t $ are independent and identically distributed, generalized Pareto with unit scale and shape $ \xi > 0 $: $ P(W_t > w) = (1 + \xi w)^{-1/\xi} $ for $ w \ge 0 $; they are independent of the scale process. The scale $ s_t > 0 $ is the gauge's intensity scale. It is a product of several factors. Each factor is piecewise constant along the sequence of wet hours: it holds a value for a run of consecutive wet hours, then takes a new value, independently of the $ W_t $. Every factor holds each value for at least 3 consecutive wet hours; runs are never shorter than 3. The factors act on different time scales: the scale varies with the storm type, from storm to storm and within storms, with the season and from year to year. The number of factors, their time scales, the laws of their values and how they relate to each other are not given and differ between gauges. $ \xi $ is the same for the whole record: one number per gauge.

Write a program `/root/estimator/estimate.py` (helper files may also be placed in `/root/estimator/`), run as

`python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`

where `<DIR>` contains `depths.csv` in the format above. It must write one JSON object with exactly the key `xi`, a finite JSON number (not a string): the estimate of $ \xi $.

The program is graded on six hidden gauge records of the same kind (same format and model; different shape parameters, record lengths and scale structures), each with 36,000 to 46,000 wet hours (the development records have 24,000 to 32,000). Each run has a 600-second wall-clock limit, no network, runs as an unprivileged user in an empty working directory (also `$HOME`) with an empty Numba cache, and nothing is kept between runs. `/root/estimator/` and the data directory are read-only during grading; write temporary files to the working directory or `/tmp`. Only the Python 3.11 standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, `numba==0.60.0` are available at grading time; anything installed during development is not. Do not depend on files outside `/root/estimator/` and the data directory.

For every hidden record the grader checks that $ |\hat\xi - \xi| \le 0.015 $ against the $ \xi $ the record was simulated with. The task passes only if the check passes on all six hidden records; there is no partial credit.
