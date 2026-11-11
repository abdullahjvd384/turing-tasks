Evidence for hedge-burst-reflexivity (#393445). Cited by README.md.

calibration_table.txt   every fit of the correct methods (reference on four realisations, comparator.py and
                        exact_variant.py on two realisations of every hidden specification), the tolerance arithmetic,
                        and the negative controls on the six hidden files (error / bound ratios)
edge_stress.txt         the reference on four class-edge datasets (edge_specs.py)
premise_table.txt       physical premise: every generated quantity against its real-world range, with sources
invariant_ledger.txt    every relation the generator fixes and the instruction sentence that states it
synthetic_plots.py/.txt the synthetic data by true role (legs, hedges, other) and the reference against the truth
                        (the reference's outputs from verifier run 1)
final_validation.txt    five verifier runs on the identical offline oracle artifact, the live correct alternatives,
                        every control (compare_runs.py)
offline_oracle.txt      the offline oracle run in the agent image (offline_oracle.py)
fault_probes.txt        reward fault probes, read-only probe, regeneration inside the verifier image (probes.py)
isolation_check.txt     exit-path isolation check output (tests/isolation_check.py, run as root in the verifier image)
control_results.json    every control graded by the real verifier image (reward, failed checks)
alternatives_results.json
                        the two correct alternatives run live in the verifier image
comparator.py           correct alternative 1, structurally independent: 12-state Markov-modulated level fitted by
                        Baum-Welch, log-spaced histograms, leg cap 25, 600 sweeps, seed 1
exact_variant.py        correct alternative 2: the reference with its approximations removed or refined (leg cap 30,
                        30-s 61-point level grid, 80 / 24 histogram bins, seed 2)
control_sem.py          the switchable stochastic EM behind the negative controls nolegs, noasym, legnofast, nofast,
                        noinherit, nolevel, hourblocks, aggregate2, noasym_legnofast (generated from the reference by
                        make_control_sem.py, shipped)
controls.py             the control programs packaged for the verifier (replay of stored estimates, baselines,
                        exploits, contract and isolation probes)
replay_answers.json     stored estimates of the negative science controls on the six hidden files, keyed by the
                        SHA-256 of trades.csv; v393492 = #393492's reference unchanged (it reports no fast share: 0),
                        smoother_s3 / smoother_s15 = GPT-6's pooled level smoother from #393492's evidence at two widths
                        (neither program is shipped here: both are #393492's code)
oracle_answers.json     the reference's stored estimates (exploit / isolation controls); fixed_answer.json: dev set 1
collect_answers.py      builds the three answer files from the fit outputs
evalv.py                errors of fit outputs against their truth (calibration_table.txt, edge_stress.txt)
run_controls.py         grades every control and runs the alternatives live with the verifier image
make_controls_table.py, controls_table.txt
                        the README controls table from the two results files
verifier_runs.py, offline_oracle.py, probes.py, probe_readonly.py, compare_runs.py
                        the final-version validation runs and their summary
edge_specs.py           the class-edge specifications
run_q.sh                the job runner that produced every host fit (one or two at once on this laptop)

The scripts were run from the development layout (dev/task-393445/), where the calibration realisations and the
fit outputs live; they are shipped so that every number can be traced to code.
