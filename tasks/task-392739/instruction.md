# Counting and Locating the Sources of a Five-Sensor Mixture

The three development datasets are located in `/root/data/dataset_1`, `/root/data/dataset_2`, and `/root/data/dataset_3`. Each holds `snapshots.npy` (for example, `/root/data/dataset_1/snapshots.npy`), an array written by `numpy.save` with 32-bit floats and shape $ (400000, 5) $: row $ t $ is the snapshot $ x_t \in \mathbb{R}^5 $ recorded by an array of five sensors. No ground truth is provided.

Every snapshot is an instantaneous linear mixture

$$
x_t = A s_t + n_t, \qquad t = 1, \dots, 400000,
$$

where the mixing matrix $ A $ is a fixed, unknown real $ 5 \times r $ matrix with $ r \in \{5, 6\} $ columns $ a_1, \dots, a_r $, each of Euclidean norm 1. For $ i \ne j $ the angle between the lines spanned by $ a_i $ and $ a_j $, $ \arccos |a_i^\top a_j| $, is at least 25 degrees. The source vectors $ s_t \in \mathbb{R}^r $ are independent and identically distributed over $ t $, and their $ r $ components (the sources) are mutually independent. Each source $ s $ has mean 0, a standard deviation $ \sigma $ between 1.0 and 1.25 and a finite fourth moment, and its law is otherwise of unknown form: its characteristic function differs from that of the Gaussian law with the same mean and variance by at least 0.06 somewhere on $ |\theta| \le 1.5 / \sigma $, that is, $ \max_{|\theta| \le 1.5/\sigma} |E\, e^{i \theta s} - e^{-\sigma^2 \theta^2 / 2}| \ge 0.06 $. Different sources may follow different laws. The noise vectors $ n_t $ are independent and identically distributed over $ t $, independent of the sources, and Gaussian with mean 0 and an unknown covariance matrix whose eigenvalues all lie between 0.02 and 0.15.

Write `/root/mixing/identify.py`; helper files may be placed in `/root/mixing/`, and the whole directory is collected. Run it using `python3 /root/mixing/identify.py --data-dir <DIR> --output <FILE>`. The output must be a JSON object with exactly two keys, `num_sources` and `mixing_columns`. `num_sources` must be the integer $ r $. `mixing_columns` must be a list of exactly `num_sources` lists, each holding five JSON numbers that form a vector of Euclidean norm between 0.999 and 1.001; the order of the columns and the sign of each column are free. The returned columns must admit a one-to-one matching with $ a_1, \dots, a_r $ in which the angle between the lines spanned by each returned column and its matched column is at most 2.5 degrees.

The program must handle six additional datasets from the same family, with different mixing matrices, numbers of sources, source laws and noise covariances, the same format and the same rules; each additional dataset also has 400,000 snapshots. Each run, one per additional dataset, must finish within 1800 seconds wall-clock using at most 2 CPUs, 4096 MB of memory and 10240 MB of disk storage. Runs have no network access, use an unprivileged user, and start with an empty working directory and Numba cache. In every run, `socket()` fails with the permission error `EACCES` (`PermissionError` in Python) for every address family other than the local `AF_UNIX` and `AF_NETLINK`, and so do `io_uring_setup()` and every 32-bit system call (`i386`). The program must not rely on processes or files persisting between runs: after each run, all of its processes are stopped and every file it created, in the working directory, in `/tmp` or anywhere else, is deleted before the next run. The program must exit with status 0 on each run. `/root/mixing/` and the supplied `--data-dir` are read-only during each run; temporary files can be written to the working directory, which is also `$HOME`, or `/tmp`.

Use only Python 3.11's standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0`. Packages installed during development will not be available in these runs.

The deliverable must meet every listed bound on each of the six additional datasets; meeting only some bounds does not satisfy the task.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
