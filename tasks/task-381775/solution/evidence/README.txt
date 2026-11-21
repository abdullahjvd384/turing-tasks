Evidence for remediation-audit-cascades (#381775 v1.1.0). Cited by README.md.

grid_comparator.py      correct alternative 1 (independent): grid-proposal Metropolis-Hastings latent times,
                        log-normal jump laws of the level factors, 18-bin duration histogram, 400 sweeps
ou_level.py             correct alternative 2: the level factors as Gaussian AR(1) chains of log L (discretised
                        log-OU, 5-min blocks, 61-point grid) instead of Markov jump chains; the rest is the
                        reference's code
fine_variant.py         sensitivity check (not an alternative): the reference with finer approximations (30-s,
                        61-point level factors, 15 proposals)
run_alternative.sh      grades one alternative or the sensitivity check LIVE with the real verifier image (as alternatives_results.json)
alternatives_results.json  both alternatives and the sensitivity check graded live in the verifier image: reward, checks, session time
logs/<name>/            for each live alternative (independent, ou_level), the sensitivity check (fine_variant) and the oracle's first verifier run
                        (oracle_run_1): diagnostics.json (output and errors per dataset) and run_times.json
                        (seconds per dataset against the 1200-s limit); raw pytest output stays outside the upload
validation.txt          offline oracle run, five verifier runs on the identical oracle artifact, live alternatives,
                        controls, reward fault probes, regeneration and isolation checks (summary)
control_results.json    every control graded by the real verifier image (reward, failed checks, live or replay)
control_margins.txt     worst check / tolerance per hidden file for every stored estimate (control_margins.py)
calibration_table.txt   every fit of the four correct methods on the hidden specifications and the class edges, and
                        the tolerance arithmetic (calibrate_table.py)
edge_specs.py           the two class-edge specifications
facts.txt               every stated range of instruction.md checked against the generator and the shipped files
premise_facts.txt       the generated ranges of the README physical-premise table (premise_facts.py)
synthetic_plots.txt     text plots of the data and the reference against the truth (synthetic_plots.py)
replay_answers.json     stored estimates of the negative science controls on the six hidden files, keyed by SHA-256
                        of events.csv: solution/estimate.py with --mode naive | iid | busystart, --level none |
                        indep, --smooth 5 | 15 | 45 (1000 sweeps each)
oracle_answers.json     the reference's estimates (exploit / isolation controls); fixed_answer.json: dev set 1

The fits were run in containers of the agent image (one numba thread per fit; the fits are deterministic and do not
depend on the thread count: identical answers and traces with one and two threads). The generic control harness
(the exploit and isolation-probe programs, the replay wrapper, the grading loop, the exit-path isolation check and the
final-validation driver) is the repository's shared verifier tooling and is not part of this folder; its results are
control_results.json, alternatives_results.json, logs/ and validation.txt. run_alternative.sh reproduces the live
grading of a correct alternative on its own.
