Evidence for unrecorded-caller-cascades (#381774). Cited by README.md.

control_results.json    every control graded by the real verifier image (reward, failed checks; run_controls.py)
control_margins.txt     worst error / tolerance per hidden file for every stored estimate (control_margins.py)
alternatives_and_runs.txt  five verifier runs on the identical oracle artifact, the reference's errors, the three live
                        correct alternatives and their distance from the reference (compare_runs.py)
determinism/run_1..5    raw reward.txt, ctrf.json and diagnostics.json of those five runs
offline_oracle.txt, fault_probes.txt, regeneration.txt, isolation_check.txt  offline oracle run; reward fault probes and the
                        read-only probe (probe_readonly.py); byte-for-byte regeneration; tests/isolation_check.py on every exit path
synthetic_plots.txt     the text plots and the reference-against-truth table of the README
controls.py             the control programs packaged for the verifier (replay of stored estimates, baselines,
                        exploits, isolation probes)
replay_answers.json     stored estimates of the negative science controls on the six hidden files (the alternatives run live),
                        keyed by SHA-256 of calls.csv (replayed by controls.py)
oracle_answers.json     the reference's stored estimates (exploit / isolation controls); fixed_answer.json: dev set 1
run_controls.py         grades every control with the verifier image
run_queue.sh            the job runner that produced every estimate (one JSON per fit, with its errors)
collect_answers.py      builds replay_answers.json, oracle_answers.json and fixed_answer.json from the job records
                        (records matched to the shipped files by SHA-256)
final_validation.sh     the final-version validation in the real images (modes build, A, B, C, R)
calibration_table.txt   every correct-method fit with its errors and the tolerance arithmetic (calibrate_table.py)
calibrate_table.py      builds calibration_table.txt from the fit outputs (exact rational arithmetic)
make_records.py         turns the fit outputs of run_queue.sh into records for collect_answers.py
mmpp_comparator.py      correct comparator: 12-state Markov-modulated level, grid Gibbs for unrecorded-call times
ar_level_variant.py     correct alternative: log-AR(1) level
exact_variant.py        correct alternative: the reference without its approximations
control_sem.py          the switchable model behind the science controls and the alternatives
science_controls.py     the science controls (plain, unrec_meanfield, unrec_level, meanfield, nolevel, smoothers)
smoother_gpt.py         GPT-6's pooled level smoother (from #392739 / #393534)
edge_specs.py           class-edge stress specifications; edge_stress.txt: the reference's errors on them
facts.py                every stated range against the generated values; facts.txt: its output
make_controls_table.py  the README controls table from control_results.json
