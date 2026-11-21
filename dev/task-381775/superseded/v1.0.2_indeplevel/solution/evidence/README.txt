Evidence for remediation-audit-cascades (#381775). Cited by README.md.

calibration_table.txt   every fit of the three correct methods (reference on the shipped hidden files and two fresh
                        realisations of each hidden specification, grid_comparator.py and fine_variant.py on the
                        shipped files) and the tolerance arithmetic (calibrate_table.py)
facts.txt               every stated range of instruction.md checked against the generator and the shipped files
edge_stress.txt         reference on two class-edge datasets (edge_specs.py) and on the development datasets
control_margins.txt     worst check / tolerance per hidden file for every stored estimate (control_margins.py)
control_results.json    every control graded by the real verifier image (reward, failed checks)
validation.txt          offline oracle run, five verifier runs on the identical oracle artifact, reward fault probes,
                        regeneration and isolation checks
grid_comparator.py      structurally independent correct method (grid Gibbs latent times, log-normal level law)
fine_variant.py         second correct alternative (the reference with finer approximations)
replay_answers.json     stored estimates of the science controls and the correct alternatives on the six hidden
                        files, keyed by SHA-256 of events.csv; the science controls are solution/estimate.py run with
                        --mode naive | iid | busystart, --nolevel, --smooth 5 | 15 | 45 (400 sweeps)
oracle_answers.json     the reference's stored estimates (exploit / isolation controls); fixed_answer.json: dev set 1
edge_specs.py           the class-edge specifications
score.py                errors of one fit output against the truth

The fits were run from the development layout (a local work directory holding the calibration realisations and fit
outputs, four fits at once on a 4-core laptop). The generic control harness (the exploit and isolation-probe
programs, the replay wrapper, the grading loop, the exit-path isolation check and the final-validation driver) is
the repository's shared verifier tooling and is not part of this folder; its results are control_results.json and
validation.txt.
