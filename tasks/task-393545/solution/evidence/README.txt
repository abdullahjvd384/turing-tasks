Evidence for depressing-synapse-coupling (#393545). Cited by README.md.

calibration_table.txt   every fit of the three correct methods (reference on the shipped hidden files and a fresh
                        realisation of each hidden specification, comparator likewise, AR-level variant on the shipped
                        files) and of every science control, with the tolerance arithmetic
facts.txt               every stated range of instruction.md checked against the generator and the shipped files
edge_stress.txt         reference and comparator on two class-edge datasets (edge_specs.py), reference on a dev set
control_margins.txt     worst error / tolerance per hidden file for every stored estimate
control_results.json    every control graded by the real verifier image (reward, failed checks)
validation.txt          offline oracle run, five verifier runs on the identical oracle artifact, reward fault probes,
                        regeneration and isolation checks
variants.py             the switchable EM behind the comparator (EFFMODE=product LEVELMODE=ar1: product-form efficacy
                        with a count term, log-AR(1) level), the AR-level variant (LEVELMODE=ar1) and the controls noeff
                        (--no-eff), nolevel (QGRID=1), tm (EFFMODE=tm), renewal (EFFMODE=renewal); command lines in
                        run_queue.sh
smoother_gpt.py         GPT-6's pooled level smoother (dev/shared/smoother_core.py, input adapted by make_smoother.py)
controls.py             the control programs packaged for the verifier (replay of stored estimates, baselines, exploits,
                        isolation probes); run_controls.py grades them in the verifier image
replay_answers.json     stored estimates of the science controls and the correct alternatives on the six hidden files,
                        keyed by SHA-256 of spikes.csv (rho_capped: the reference's fit scaled to spectral radius 0.99)
oracle_answers.json     the reference's stored estimates (exploit / isolation controls); fixed_answer.json: dev set 1
collect_answers.py, calibrate_table.py, control_margins.py, facts.py, make_controls_table.py, summarize_final.py,
normalize_outputs.py, stale_check.py
                        build the files above from the fit outputs (normalize_outputs.py applies the post-fit rule
                        "entries below 0.01 reported as 0" to stored estimates; stale_check.py guards the regenerated
                        hidden_3 / hidden_5)
isolation_check.py      exit-path isolation check (run as root inside the verifier image)
final_validation.sh, build_images.sh, regen_check.sh, time_ref.sh
                        the final-version Docker runs (stream A: offline oracle + five verifier runs; stream B: controls,
                        fault probes, isolation, regeneration; regen_check.sh: regeneration only, run after the
                        last generator change; all three need REPO set to the repository root)
edge_specs.py           the class-edge specifications
run_queue.sh            the job runner that produced every fit output

The scripts were run from the development layout (dev/task-393545/), where the calibration realisations and the fit
outputs live; they are shipped so that every number can be traced to code.
