# Folding Kinetics at an Unmeasured Force from Constant-Force Extension Records

The three development datasets are located in `/root/data/dataset_1`, `/root/data/dataset_2`, and `/root/data/dataset_3`. Each contains the extension records of one molecular construct held at constant force, one trajectory per force setting. No ground truth is provided.

Each dataset contains `trajectories.csv` (for example, `/root/data/dataset_1/trajectories.csv`), with columns `trajectory`, `force_pN`, `interval_ms`, and `samples`: the constant force $ f $ in piconewtons applied during the trajectory, the sampling interval in ms, and the number of samples. `traces.csv` (for example, `/root/data/dataset_1/traces.csv`) has columns `trajectory` and `extension_nm`, one row per sample, in time order within each trajectory. `query.json` (for example, `/root/data/dataset_1/query.json`) holds the keys `force_pN`, `a_nm`, and `b_nm`, which define the target force $ f^* $ and two extensions $ a < b $.

The extension $ x(t) $ in nm of the molecule held at force $ f $ is a diffusion whose probability density $ p(x, t) $ obeys

$$
\frac{\partial p}{\partial t} = \frac{\partial}{\partial x} \left[ D(x) \left( \frac{\partial p}{\partial x} + p \, \frac{\partial U_f}{\partial x} \right) \right], \qquad U_f(x) = G_0(x) - \frac{f x}{k_B T},
$$

with $ k_B T = 4.11 \text{ pN nm} $. The free-energy profile $ G_0 $ (in units of $ k_B T $) and the diffusivity $ D $ (in nm$ ^2 $/ms) are the same for every trajectory of a dataset; their forms are unspecified and differ between datasets. $ G_0 $ is twice continuously differentiable with $ |G_0''(x)| \le 8 $ per nm$ ^2 $, $ 1 \le D(x) \le 30 $, and $ |d \ln D / dx| \le 0.5 $ per nm. At every measured force and at $ f^* $, $ U_f(x) $ exceeds its minimum by at least 5 wherever $ x < -4 $ nm or $ x > 26 $ nm. Each trajectory starts from the stationary density, proportional to $ e^{-U_f(x)} $, and trajectories are independent. Each recorded value is $ x + \epsilon $ at the sampling time, where the $ \epsilon $ are normal errors, independent of each other and of $ x $, with mean 0 and a standard deviation $ \sigma $ that is unknown, the same for every trajectory of a dataset, and between 0.3 and 2 nm.

For the same molecule held at $ f^* $, $ \tau_{ab} $ is the mean time for $ x $, started at $ a $, to first reach $ b $, and $ \tau_{ba} $ is the mean time to first reach $ a $ when started at $ b $, both in ms. $ f^* $ lies outside the range of the measured forces of the dataset, at most 2 piconewtons beyond it.

Write `/root/estimator/estimate.py`; helper files may be placed in `/root/estimator/`, and the whole directory is collected. Run it using `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`. The output must be a JSON object with exactly two keys, `tau_ab_ms` and `tau_ba_ms`, whose values are positive numbers estimating $ \tau_{ab} $ and $ \tau_{ba} $ in ms.

The program must handle five additional datasets from the same family, with different profiles, diffusivities, noise levels, forces and target values, the same format and the same rules. Each additional dataset contains between 4 and 6 trajectories of between 40,000 and 70,000 samples each, between 230,000 and 300,000 samples in total (the development datasets have between 250,000 and 300,000), with sampling intervals between 0.04 and 0.08 ms. Each run, one per additional dataset, must finish within 600 seconds wall-clock using at most 2 CPUs, 4096 MB of memory and 10240 MB of disk storage. Runs have no network access, use an unprivileged user, and start with an empty working directory and Numba cache. In every run, `socket()` fails with the permission error `EACCES` (`PermissionError` in Python) for every address family other than the local `AF_UNIX` and `AF_NETLINK`, and so do `io_uring_setup()` and every 32-bit system call (`i386`). The program must not rely on processes or files persisting between runs: after each run, all of its processes are stopped and every file it created, in the working directory, in `/tmp` or anywhere else, is deleted before the next run. The program must exit with status 0 on each run. `/root/estimator/` and the supplied `--data-dir` are read-only during each run; temporary files can be written to the working directory, which is also `$HOME`, or `/tmp`.

Use only Python 3.11's standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0`. Packages installed during development will not be available in these runs.

For `tau_ab_ms`, the absolute value of the natural logarithm of the ratio of the estimate to the true value must not exceed 0.54, and for `tau_ba_ms` it must not exceed 0.52. The deliverable must meet every listed bound on each of the five additional datasets; meeting only some bounds does not satisfy the task.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
