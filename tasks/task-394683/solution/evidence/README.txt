Evidence for split-order-reflexivity (#394683). Cited by README.md.

calibration_table.txt   every fit of the three correct methods (reference, mmpp_comparator.py, ar_level_variant.py)
                        and the tolerance arithmetic (calibrate_table.py)
facts.txt               every stated range of instruction.md checked against the generator and the shipped files
                        (facts.py)
edge_stress.txt         reference on four class-edge datasets (edge_specs.py, edge_table.py)
control_margins.txt     worst error / tolerance per hidden file for every stored estimate (control_margins.py)
control_results.json    every control graded by the real verifier image (reward, failed checks)
validation.txt          offline oracle run, five verifier runs on the identical oracle artifact, reward fault probes,
                        regeneration and isolation checks (final_validation.sh, summarize_final.py)
isolation_check.py      exit-path isolation check (run as root inside the verifier image)
mmpp_comparator.py      structurally independent correct method (finite-state Markov-modulated level)
ar_level_variant.py     second correct alternative (log-AR(1) level)
science_controls.py     v393492, plain, noinherit, nolevel, hourblocks controls
control_sem.py          the switchable stochastic EM behind noinherit (the reference's model with the plan scoring
                        as a switch; mode noplan = #393492's model with a pooled kernel)
meanfield_plan.py       the meanfield control (plans as a Poissonized continuation channel)
smoother_gpt.py         GPT-6's pooled level smoother (from #392739 via #393474, #393534 and #393492), unchanged
controls.py             the control programs packaged for the verifier (replay of stored estimates, baselines,
                        exploits, isolation probes)
replay_answers.json     stored estimates of the science controls and the two correct alternatives on the six
                        hidden files, keyed by SHA-256 of trades.csv (replayed by controls.py)
oracle_answers.json     the reference's stored estimates (exploit / isolation controls); fixed_answer.json: dev set 1
run_controls.py         grades every control with the verifier image
run_queue.py            the job runner that produced every estimate (SHA-256 of trades.csv taken before each fit)
collect_answers.py      builds replay_answers.json, oracle_answers.json and fixed_answer.json from the job records
edge_specs.py           the class-edge specifications

The scripts were run from the development layout (dev/task-394683/evidence/ and solution/), where the stored
estimates and the calibration realisations (generate_data.py --only <spec> --seed-offset K) live; they are shipped
so that every number can be traced to code.
