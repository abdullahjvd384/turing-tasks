Evidence for trade-burst-reflexivity (#393492). Cited by README.md.

calibration_table.txt   every fit of the four correct methods (reference, mmpp_comparator.py, ar_level_variant.py,
                        exact_variant.py) and the tolerance arithmetic
facts.txt               every stated range of instruction.md checked against the generator and the shipped files
edge_stress.txt         reference on four class-edge datasets (edge_specs.py)
control_margins.txt     worst error / tolerance per hidden file for every stored estimate
control_results.json    every control graded by the real verifier image (reward, failed checks)
validation.txt          offline oracle run, five verifier runs on the identical oracle artifact, reward fault probes,
                        regeneration and isolation checks
isolation_check.py      exit-path isolation check (run as root inside the verifier image)
mmpp_comparator.py      structurally independent correct method (finite-state Markov-modulated level)
ar_level_variant.py     second correct alternative (log-AR(1) level)
exact_variant.py        third correct alternative (the reference without its approximations)
science_controls.py     plain, v393534, meanfield, noinherit, aggregate2, nolevel, hourblocks controls
control_sem.py          the switchable stochastic EM behind plain / v393534 / meanfield / noinherit (and the decision
                        fit inside aggregate2): #393534's reference with the burst rule and the scoring as switches
smoother_gpt.py         GPT-6's pooled level smoother (from #392739 via #393474 and #393534), input adapted
controls.py             the control programs packaged for the verifier (replay of stored estimates, baselines,
                        exploits, isolation probes)
replay_answers.json     stored estimates of the science controls and the three correct alternatives on the six
                        hidden files, keyed by SHA-256 of trades.csv (replayed by controls.py)
oracle_answers.json     the reference's stored estimates (exploit / isolation controls); fixed_answer.json: dev set 1
run_controls.py         grades every control with the verifier image; final_validation.sh: the final-version run
run_queue.py            the job runner that produced every estimate (SHA-256 of trades.csv taken before each fit)
edge_specs.py           the class-edge specifications

The scripts were run from the development layout (dev/task-393492/evidence/ and solution/), where the stored
estimates and the calibration realisations live; they are shipped so that every number can be traced to code.
