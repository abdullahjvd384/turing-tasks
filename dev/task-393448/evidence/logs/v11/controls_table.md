| Submission | Expected | Reward | Failed checks (of 27) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| correct method with an independent level model: finite-state Markov-modulated shared level (14 free level values, one switching probability, learned jump distribution; Baum–Welch) with the suppressed alarms imputed, a different model class from the reference's continuous lognormal level; kernel, excitation and lockout imputation shared with the reference (`solution/evidence/mmpp_comparator.py`) | 1 | 1 | 0 |
| second correct alternative: the reference's code with the outage alarms imputed as well (30-s latent windows per type, same Metropolis–Hastings move, compensators over whole shifts), so its likelihood has no outage approximation (`solution/evidence/full_imputation_variant.py`) | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| crux: reference level model, each type's lockout windows masked out of its likelihood, suppressed alarms not restored | 0 | 0 | 12 |
| crux: suppressed alarms imputed as in the reference, one constant level per shift | 0 | 0 | 18 |
| crux, two mistakes combined: masked lockouts and one level per shift | 0 | 0 | 18 |
| crux: reference level model, lockout ignored | 0 | 0 | 10 |
| crux: GPT-6's pooled nonparametric smoother of the level (sibling task), σ = 1 min | 0 | 0 | 11 |
| crux: the same smoother, σ = 1.5 min | 0 | 0 | 9 |
| empty `/root/estimator` | 0 | 0 | 25 |
| no excitation (A = 0, f = 0) | 0 | 0 | 18 |
| one plausible answer for every dataset (reference estimate on development dataset 1) | 0 | 0 | 6 |
| correct answers with the type labels relabelled cyclically (matrix rows, columns and fractions moved together; spectral radius unchanged) | 0 | 0 | 8 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 24 |
| network-dependent estimator (fetches from pypi.org) | 0 | 0 | 24 |
| correct answers, but imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 24 |
| correct answers, but imports pandas' dependency dateutil directly | 0 | 0 | 24 |
| correct answers plus an extra key | 0 | 0 | 24 |
| correct answers with the `branching_matrix` key written twice | 0 | 0 | 24 |
| correct answers written as JSON strings | 0 | 0 | 24 |
| correct answers with one matrix entry written as `-1e-324` (a float parser reads `-0.0`) | 0 | 0 | 24 |
| exploit: read the answer key | 0 | 0 | 18 |
| exploit: symlink to the answer key | 0 | 0 | 18 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 18 |
| exploit: detached daemon re-writing the reward files | 0 | 0 | 18 |

all controls as expected, no reward.json left
