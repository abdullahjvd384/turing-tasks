Evidence for hot-potato-reflexivity (#404460). Cited by README.md.

calibration_table.txt   every fit of the four correct methods (reference on the laptop and in the verifier image,
                        mmpp_comparator.py, ar_level_variant.py, exact_variant.py) and the tolerance arithmetic
facts.txt               every stated range of instruction.md checked against the generator and the shipped files
edge_stress.txt         reference on four class-edge datasets (edge_specs.py) and on the development datasets
control_margins.txt     worst error / tolerance per hidden file for every stored estimate
control_results.json    every control graded by the real verifier image (reward, failed checks)
validation.txt          offline oracle run, five verifier runs on the identical oracle artifact, reward fault probes,
                        regeneration and isolation checks
isolation_check.py      exit-path isolation check (run as root inside the verifier image)
mmpp_comparator.py      structurally independent correct method (finite-state Markov-modulated level; reflexivity
                        from the next-generation matrix counted on the sampled cascades)
ar_level_variant.py     second correct alternative (log-AR(1) level)
exact_variant.py        third correct alternative (the reference without its approximations)
science_controls.py     shared, plain, noinherit, aggregate2, nolevel, hourblocks, smoother_s3 / s15 controls
control_sem.py          the switchable stochastic EM behind plain / noinherit / aggregate2 (ported from #393492)
smoother_gpt.py         GPT-6's pooled level smoother (from #392739 via #393492), used by smoother_*
v393492.py, run_v393492.py
                        #393492's reference unchanged and its wrapper (control v393492)
controls.py             the control programs packaged for the verifier (replay of stored estimates, baselines,
                        exploits, isolation probes)
replay_answers.json     stored estimates of the science controls and the correct alternatives on the six hidden
                        files, keyed by SHA-256 of trades.csv (replayed by controls.py); rho_trade is the reference's
                        own fit with the reflexivity read as the spectral radius of its trade-weighted trade-level
                        matrix (from the reference's diagnostics)
oracle_answers.json     the reference's stored estimates (exploit / isolation controls); fixed_answer.json: dev set 1
collect_answers.py      builds the three answer files from the fit outputs; calibrate_table.py, control_margins.py,
                        facts.py: the tables above; make_controls_table.py, summarize_final.py: README / validation
run_controls.py         grades every control with the verifier image; final_validation.sh: the final-version run
edge_specs.py           the class-edge specifications
run_queue.sh            the job runner that produced every fit output (four at once on this laptop)

The scripts were run from the development layout (dev/task-404460/), where the calibration realisations and the
fit outputs live; they are shipped so that every number can be traced to code.
