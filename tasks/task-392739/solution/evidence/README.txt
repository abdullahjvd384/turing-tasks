Evidence for post-alarm-silence (#392739). Cited by README.md.

calibration_table.txt   every fit of the four correct methods (reference, mmpp_comparator.py, ar_level_variant.py,
                        exact_variant.py) and the tolerance arithmetic (calibrate_table.py)
facts.txt               every stated range of instruction.md checked against the generator and the shipped files
                        (facts.py)
edge_stress.txt         reference on four class-edge datasets (edge_specs.py)
control_margins.txt     worst error / tolerance per hidden file for every stored estimate (control_margins.py)
control_results.json    every control graded by the real verifier image (reward, failed checks)
validation.txt          offline oracle run, five verifier runs on the identical oracle artifact, reward fault probes,
                        regeneration and isolation checks (final_validation.sh, run_parallel_validation.sh)
isolation_check.py      exit-path isolation check (run as root inside the verifier image)
mmpp_comparator.py      structurally independent correct method (finite-state Markov-modulated level)
ar_level_variant.py     second correct alternative (log-AR(1) level)
exact_variant.py        third correct alternative (the reference without its approximations)
control_sem.py          plain, heur, exoonly, nolevel science controls (the reference's sampler with one crux removed)
v393534_reference.py    #393534's reference unchanged (alarm clusters and level, no silence): control v393534
smoother_gpt.py         GPT-6's pooled level smoother (from #392739's first design via #393474 and #393534)
controls.py             the control programs packaged for the verifier (replay of stored estimates, baselines,
                        exploits, isolation probes); run_controls.py grades them with the verifier image
replay_answers.json     stored estimates of the science controls and the three correct alternatives on the six
                        hidden files, keyed by SHA-256 of calls.csv (replayed by controls.py; collect_answers.py)
oracle_answers.json     the reference's stored estimates (exploit / isolation controls); fixed_answer.json: dev set 1
run_queue.py            the job runner that produced every estimate (SHA-256 of calls.csv taken before each fit)

The scripts were run from the development layout (dev/task-392739/evidence/), where the stored estimates and the
calibration realisations live; they are shipped so that every number can be traced to code. The calibration and
edge realisations are regenerated with tests/generate_data.py --only NAME --seed-offset K and edge_specs.py.
