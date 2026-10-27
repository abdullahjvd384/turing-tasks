# Far-Field Arrival Times of Intermittently Transported Particles

Three development datasets are located in `/root/data/dataset_1`, `/root/data/dataset_2` and `/root/data/dataset_3`. Each holds `arrivals.csv` (for example `/root/data/dataset_1/arrivals.csv`) and `query.json` (for example `/root/data/dataset_1/query.json`). No reference values are provided.

`arrivals.csv` has the header line `particle,t1,t2,t3` followed by one line per particle: its integer label and its first arrival times $ t_1 < t_2 < t_3 $ (in time units, six decimals) at three detectors placed along a straight channel. `query.json` is a JSON object with three keys: `detector_distances`, the list of the three detector distances $ L_1 < L_2 < L_3 $ from the release point (in length units, $ L_3 \le 10 $); `query_distance`, one farther distance $ L_q $ with $ 5 L_3 \le L_q \le 100 $; and `levels`, the list `[0.1, 0.5, 0.9]`.

Every particle is released at position 0 at time 0 and moves along the channel axis. Each particle carries an internal state that is not recorded; it follows a continuous-time Markov chain on at most three states with constant transition rates, every direct transition rate between two distinct states being at least 0.04 per time unit, started from the chain's stationary law, and the mean dwell time in each state is between 0.5 and 25 time units. While the state is $ k $ the particle drifts at the constant velocity $ v_k $, where $ 0.1 \le v_k \le 2.5 $, and Brownian motion with diffusivity $ D $, the same in every state and with $ 0.002 \le D \le 0.1 $, is superimposed: the position $ X $ obeys

$$
dX = v_{S(t)} \, dt + \sqrt{2 D} \, dW ,
$$

where $ W $ is a standard Brownian motion independent of the state process $ S $. Particles do not interact, and the detectors neither stop nor perturb them. The recorded $ t_j $ is the first time the particle's position reaches $ L_j $. The file lists every released particle, between 10,000 and 30,000 of them.

Write `/root/transit/predict.py`; helper files may be placed in `/root/transit/`, and the whole directory is collected. Run it using `python3 /root/transit/predict.py --data-dir <DIR> --output <FILE>`, where `<DIR>` holds `arrivals.csv` and `query.json`. The output must be a JSON object with exactly three keys, `t10`, `t50` and `t90`: the 0.1, 0.5 and 0.9 quantiles of the first arrival time at the distance $ L_q $ of a particle released as described, each a finite positive JSON number, with `t10` smaller than `t50` and `t50` smaller than `t90`. Each quantile must be within a relative error of 0.02 of its exact value: $ | \hat{t}_p / t_p - 1 | \le 0.02 $ for $ p \in \{ 0.1, 0.5, 0.9 \} $.

The program must handle six additional datasets from the same family, with different velocities, transition rates, diffusivities, detector distances, query distances and particle counts within the ranges above, the same format and the same rules. Each run, one per additional dataset, must finish within 3600 seconds wall-clock using at most 2 CPUs, 4096 MB of memory and 10240 MB of disk storage. Runs have no network access, use an unprivileged user, and start with an empty working directory and Numba cache. In every run, `socket()` fails with the permission error `EACCES` (`PermissionError` in Python) for every address family other than the local `AF_UNIX` and `AF_NETLINK`, and so do `io_uring_setup()` and every 32-bit system call (`i386`). The program must not rely on processes or files persisting between runs: after each run, all of its processes are stopped and every file it created, in the working directory, in `/tmp` or anywhere else, is deleted before the next run. The program must exit with status 0 on each run. `/root/transit/` and the supplied `--data-dir` are read-only during each run; temporary files can be written to the working directory, which is also `$HOME`, or `/tmp`.

Use only Python 3.11's standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0`. Packages installed during development will not be available in these runs.

The deliverable must meet every listed bound on each of the six additional datasets; meeting only some bounds does not satisfy the task.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
