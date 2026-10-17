# Selective Publication: Mean Effect Estimation

The development data contains three research literatures in `/root/data/literature_1`, `/root/data/literature_2`, and `/root/data/literature_3`. Each represents the published record of one research field. No ground truth is provided.

Each directory contains `studies.csv` (for example, `/root/data/literature_1/studies.csv`), with one row per published study and two columns: `estimate` is the estimated effect in standardised units, and `std_error` is its reported standard error.

Many studies were conducted in each field, but only published studies appear in the files; the number of unpublished studies is unknown. Each study $ i $ has a true effect $ \theta_i $, independently drawn from a distribution $ G $ specific to its literature. The form of $ G $ is not given. Its standard deviation is at most 0.5, and less than $ 10^{-6} $ of its mass lies outside $ [-3, 3] $. Across all studies conducted, the true effect is independent of the study's standard error $ s_i $. The reported estimate follows $ y_i \sim N(\theta_i, s_i^2) $, with $ s_i $ exactly equal to the reported standard error.

Across all studies conducted, standard errors lie between 0.1 and 0.5. Their distribution over this range is continuous, is not given, and differs between literatures. A study's publication probability depends only on $ t_i = y_i / s_i $, through one function $ p(t) $ per literature that is shared by all studies in that literature. The form of each publication function is not given, and $ p $ is never less than one tenth of its maximum. Studies are independent of one another, and no study replicates another.

Write the program to `/root/estimator/estimate.py`. Helper files may also be placed in `/root/estimator/`; the entire directory is collected. The invocation is `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`, where `<DIR>` contains `studies.csv` in the format described above. The output must be one JSON object with exactly one key, `mean_effect`, containing a finite JSON number (not a string). It is the mean of $ G $, over all studies conducted, published or not.

Evaluation uses six hidden literatures of the same kind and format, with different true-effect distributions and publication functions. Each contains 10,000–12,000 published studies, as do the development literatures.

Each run has a 600-second wall-clock limit, 2 CPUs, 4096 MB of memory and 10240 MB of disk storage, no network access, and runs as an unprivileged user. During grading, creating any socket other than a local `AF_UNIX` or `AF_NETLINK` socket fails with a permission error, and so do `io_uring` and 32-bit system calls. A run counts only if the program exits with status 0. The working directory, which is also `$HOME`, and the Numba cache start empty. After each run, all of its processes are stopped and every file it created, in the working directory, in `/tmp` or anywhere else, is deleted before the next run. `/root/estimator/` and the supplied `--data-dir` are read-only; temporary files must be written to the working directory or `/tmp`. The available environment is Python 3.11 with the standard library, `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0`. Packages installed during development will not be available, and the program must not depend on files outside `/root/estimator/` and `--data-dir`.

For each hidden literature, the absolute difference between `mean_effect` and the true mean of $ G $ must be at most 0.040. The task receives a reward of 1 only if this check passes for all six hidden literatures; there is no partial credit.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
