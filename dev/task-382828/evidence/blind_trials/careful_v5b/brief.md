# Tully–Fisher Relation Calibration

(Trial brief. Paths: `C:/Users/abdul/tf_trials/careful7` is this folder. Use only the Python interpreter
`C:/Users/abdul/tf_trials/venv/Scripts/python.exe`, which has exactly the packages available at
grading.)

The three development surveys are stored in `C:/Users/abdul/tf_trials/careful7/data/survey_1`, `C:/Users/abdul/tf_trials/careful7/data/survey_2`, and `C:/Users/abdul/tf_trials/careful7/data/survey_3`. Each is a redshift survey of spiral galaxies with B-band photometry and HI line-width measurements. No ground truth is provided.

Each survey contains `galaxies.csv` and `survey.json`. The CSV has one row per galaxy, with `galaxy` (integer ID), `cz` (CMB-frame recession velocity in km/s), `mag` (measured apparent B-band magnitude corrected for Galactic and internal extinction), `mag_err` (its error standard deviation), `logw` (measured log10 of the inclination-corrected HI line width W in km/s), and `logw_err` (its error standard deviation). The JSON file provides `mag_limit`, `cz_min`, `cz_max` in km/s, and `sigma_v` in km/s.

Galaxies are uniformly distributed in space, with constant number density throughout and around the survey volume, and their intrinsic properties do not depend on position. For a galaxy at true distance d, the Hubble velocity is r = H0 d, where H0 = 100 km/s/Mpc. The distance modulus is mu = 5 log10(r) + 15, with r expressed in km/s; this is the zero-point convention used by the verifier.

The observed recession velocity `cz` is r plus an independently drawn peculiar velocity from a normal distribution with mean zero and standard deviation `sigma_v`. The true apparent magnitude is M + mu, where M is the absolute magnitude. The measured `mag` adds a normal error with standard deviation `mag_err` to the true apparent magnitude, while `logw` adds a normal error with standard deviation `logw_err` to the true eta = log10 W. These measurement errors are mutually independent and independent of all other quantities, and their stated standard deviations are exact.

The catalogue includes every galaxy whose measured `mag` is <= `mag_limit` and whose `cz` lies between `cz_min` and `cz_max`, inclusive; no other galaxies are included. In the population, the mean absolute magnitude at true line width eta follows a + b (eta - 2.5) for every eta. The scatter of M around this relation has mean zero at every eta. Its distribution is not specified and may vary with eta. The population distribution of eta, known as the line-width function, is also unspecified.

Place the program at `C:/Users/abdul/tf_trials/careful7/estimator/estimate.py`. Helper files may be kept in `C:/Users/abdul/tf_trials/careful7/estimator/`, and the entire directory will be collected. It is run as:

`python3 C:/Users/abdul/tf_trials/careful7/estimator/estimate.py --data-dir <DIR> --output <FILE>`

The supplied `<DIR>` contains `galaxies.csv` and `survey.json` in the format described above. The program must write a JSON object with exactly three keys:

- `zero_point`: the estimate of a, in magnitudes (a JSON number);
- `slope`: the estimate of b, in magnitudes per dex (a JSON number);
- `scatter_quantiles`: a list of three lists of two JSON numbers, in magnitudes. They describe the scatter eps = M - (a + b (eta - 2.5)) in the galaxy population (the same population as the relation, not only the catalogue galaxies), at the true line width and without any measurement error. The first inner list is for eta = 2.35, the second for eta = 2.55 and the third for eta = 2.75; each inner list is [10th percentile, 90th percentile] of the distribution of eps at that eta.

Grading uses six hidden surveys from the same data family, each containing 20,000–24,000 galaxies and following the same column definitions and conventions. Their survey limits, velocity ranges, `sigma_v`, measurement-error levels, line-width function, scatter distribution, and relation parameters differ from survey to survey. Do not depend on information outside the supplied data, `C:/Users/abdul/tf_trials/careful7/estimator/`, and the specified `--data-dir`.

Each run has a 600-second wall-clock limit (on 2 CPUs with 4 GB of memory). It runs without network access as an unprivileged user, with an empty working directory (also `$HOME`) and an empty Numba cache. Nothing is retained between runs. The directories `estimator/` and `--data-dir` are read-only during grading, so temporary and cache files must be written to the working directory or `/tmp`. Only Python 3.11's standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0` are available; packages installed during development will not be available.

For each hidden survey, the grader compares, using absolute error, `zero_point` against the true a, `slope` against the true b, and each of the six numbers in `scatter_quantiles` against its true value. The allowed error is 0.03 mag for `zero_point`, 0.13 mag/dex for `slope`, and 0.15 mag for each scatter quantile. All checks must pass on every hidden survey for the task to pass. There is no partial credit.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
