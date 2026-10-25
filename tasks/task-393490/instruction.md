# First-Passage Times of a Force-Clamped Molecule at Unrecorded Forces

The three development datasets are located in `/root/data/dataset_1`, `/root/data/dataset_2`, and `/root/data/dataset_3`. Each holds force-clamp recordings of one molecule's extension. No ground truth is provided.

Each dataset contains `frames.csv` (for example, `/root/data/dataset_1/frames.csv`), `setup.json` (for example, `/root/data/dataset_1/setup.json`), and `query.json` (for example, `/root/data/dataset_1/query.json`). `frames.csv` has one row per trace and frame, sorted by `trace` and `frame`, with columns `trace`, `frame` (numbered from 1 in each trace) and `position_nm`. `setup.json` gives `frame_interval_ms`, `kT_pN_nm`, `noise_sd_nm` and `trace_force_pN`, the constant force of each trace in piconewtons, keyed by the trace number. In every dataset `frame_interval_ms` is 1.0 and `kT_pN_nm` is 4.11. Every dataset has traces at three different forces.

The extension $ q(t) $, in nm, stays in $ [0, 12] $ with reflecting ends and follows the Itô equation

$$
dq = \left[ D(q) \left( \frac{F}{k_B T} - G'(q) \right) + D'(q) \right] dt + \sqrt{2 D(q)}\, dW
$$

at the trace's force $ F $, where $ W $ is a standard Brownian motion, $ t $ is in ms and $ k_B T $ is `kT_pN_nm`. $ G $, in units of $ k_B T $, is the molecule's free-energy profile at zero force, and $ D $, in nm²/ms, is its diffusivity; both are unknown, of unspecified form, and the same for every trace of a dataset. $ G $ is twice continuously differentiable with $ |G''(q)| \le 30 $ per nm², and $ D $ is continuously differentiable with $ 0.1 \le D(q) \le 4 $ and $ |D'(q)| \le 2 D(q) $ per nm, for every $ q $ in $ [0, 12] $. Each trace starts in equilibrium at its force: $ q(0) $ has density proportional to $ \exp(-G(q) + F q / k_B T) $ on $ [0, 12] $. Frame $ k $ of a trace covers the time from $ (k - 1)\Delta $ to $ k \Delta $, where $ \Delta $ is `frame_interval_ms`, and the camera exposes during the whole frame: `position_nm` is the average of $ q(t) $ over that interval plus independent Gaussian noise with mean 0 and standard deviation `noise_sd_nm`.

`query.json` gives `q_start_nm`, `q_end_nm` and `forces_pN`, a list of two forces. In every dataset `q_start_nm` is smaller than `q_end_nm` and both lie strictly between 0 and 12, the first entry of `forces_pN` is below the smallest force of the dataset's traces, and the second is above the largest. For a force $ F $, let $ T(F) $ be the mean time, in ms, for $ q $ started at `q_start_nm` to first reach `q_end_nm` when the molecule follows the equation above at the constant force $ F $.

Write `/root/estimator/estimate.py`; helper files may be placed in `/root/estimator/`, and the whole directory is collected. Run it using `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`. The output must be a JSON object with exactly two keys, `log10_mfpt_1` and `log10_mfpt_2`, whose values are finite numbers: `log10_mfpt_k` estimates $ \log_{10} T(F_k) $, where $ F_k $ is entry $ k $ of `forces_pN`.

The program must handle six additional datasets from the same family, with different parameters, the same format and the same rules. Each additional dataset has 12 traces of 20,000 frames each, four at each of its three forces, as many as each development dataset. Each run, one per additional dataset, must finish within 1800 seconds wall-clock using at most 2 CPUs, 4096 MB of memory and 10240 MB of disk storage. Runs have no network access, use an unprivileged user, and start with an empty working directory and Numba cache. In every run, `socket()` fails with the permission error `EACCES` (`PermissionError` in Python) for every address family other than the local `AF_UNIX` and `AF_NETLINK`, and so do `io_uring_setup()` and every 32-bit system call (`i386`). The program must not rely on processes or files persisting between runs: after each run, all of its processes are stopped and every file it created, in the working directory, in `/tmp` or anywhere else, is deleted before the next run. The program must exit with status 0 on each run. `/root/estimator/` and the supplied `--data-dir` are read-only during each run; temporary files can be written to the working directory, which is also `$HOME`, or `/tmp`.

Use only Python 3.11's standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0`. Packages installed during development will not be available in these runs.

The absolute error of `log10_mfpt_1` must not exceed 0.050, and the absolute error of `log10_mfpt_2` must not exceed 0.030. The deliverable must meet every listed bound on each of the six additional datasets; meeting only some bounds does not satisfy the task.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
