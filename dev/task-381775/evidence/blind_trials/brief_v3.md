# Task brief

Development data: three literatures in `/root/data/literature_1`, `/root/data/literature_2` and `/root/data/literature_3`. Each is the published record of one research field. No ground truth is provided for them.

Each directory holds `studies.csv` (for example `/root/data/literature_1/studies.csv`) with one row per published study and the columns `estimate` and `std_error`: the study's estimate of the effect it measured, in standardised units, and the standard error of that estimate.

In each field many studies were run. Study $ i $ has its own true effect $ \theta_i $. The true effects are independent draws from a distribution $ G $ whose form is not given, and a study's true effect is independent of its standard error $ s_i $. The study's estimate is $ y_i \sim N(\theta_i, s_i^2) $, with $ s_i $ exactly the reported standard error. Among all studies run, the standard errors lie between 0.1 and 0.5; their distribution over that range is continuous, is not given and differs from one literature to another. A study was published with a probability that depends only on $ t_i = y_i / s_i $, through a function $ p(t) $ that is the same for every study of a literature and whose form is not given; $ p $ is never below one tenth of its maximum. The file lists the published studies only: the unpublished ones are not recorded and their number is not given. Studies are independent of each other and no study replicates another.

Write a program `/root/estimator/estimate.py` (helper files may also be placed in `/root/estimator/`), run as

`python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`

where `<DIR>` contains `studies.csv` in the format above. It must write one JSON object with exactly the key `mean_effect`, a JSON number: the mean of $ G $, that is the mean true effect over all studies run in the field, published or not.

The program is graded on six hidden literatures of the same kind (same format; different distributions of true effects and different publication functions), each with 10,000 to 12,000 published studies, like the development literatures. Each run has a 600-second wall-clock limit, no network, runs as an unprivileged user in an empty working directory (also `$HOME`) with an empty Numba cache, and nothing is kept between runs. `/root/estimator/` and the data directory are read-only during grading; write temporary files to the working directory or `/tmp`. Only the Python 3.11 standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, `numba==0.60.0` are available at grading time. Do not depend on files outside `/root/estimator/` and the data directory.

For every hidden literature the grader checks that the absolute error of `mean_effect` is at most 0.040, against the mean of the distribution the true effects of that literature were simulated from. The task passes only if the check passes on all six hidden literatures; there is no partial credit.
