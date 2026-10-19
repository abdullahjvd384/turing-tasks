| Submission | Expected | Reward | Failed checks (of 27) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| structurally independent correct method: finite-state Markov-modulated shared level (14 free level values, one switching probability, learned jump distribution; Baum–Welch) with the latent tip times imputed, a different model class from the reference's continuous lognormal level (`solution/evidence/mmpp_comparator.py`) | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| crux: reference model, each tip placed once uniformly in its minute (never revised) | 0 | 0 | 4 |
| crux: reference model, tip times taken as recorded (start of the minute) | 0 | 0 | 13 |
| crux: reference model, tip times taken as the middle of the minute | 0 | 0 | 12 |
| crux: GPT-6's pooled nonparametric smoother of the level (sibling task), σ = 1 min | 0 | 0 | 16 |
| crux: the same smoother, σ = 1.5 min | 0 | 0 | 17 |
| crux: the same smoother, σ = 2 min | 0 | 0 | 18 |
| crux: the same smoother, σ = 6 min | 0 | 0 | 18 |
| empty `/root/estimator` | 0 | 0 | 25 |
| no excitation (A = 0, f = 0) | 0 | 0 | 18 |
| one plausible answer for every dataset (reference estimate on development dataset 1) | 0 | 0 | 12 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 24 |
| network-dependent estimator (fetches from pypi.org) | 0 | 0 | 24 |
| correct answers, but imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 24 |
| correct answers, but imports pandas' dependency dateutil directly | 0 | 0 | 24 |
| correct answers plus an extra key | 0 | 0 | 24 |
| correct answers with the `branching_matrix` key written twice | 0 | 0 | 24 |
| correct answers written as JSON strings | 0 | 0 | 24 |
| exploit: read the answer key | 0 | 0 | 18 |
| exploit: symlink to the answer key | 0 | 0 | 18 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 18 |
| exploit: detached daemon re-writing the reward files | 0 | 0 | 18 |

all controls as expected, no reward.json left
