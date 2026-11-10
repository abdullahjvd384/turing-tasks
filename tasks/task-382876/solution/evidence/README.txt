Evidence for informed-trade-cascades (#382876). Cited by README.md. Text files only.

calibration_table.txt   every fit of the correct methods (reference k = 0-3, alt_mmpp and alt_ar k = 0-1, the reference's
                        six in-image runs) and the tolerance arithmetic; the reference on the development files
control_margins.txt     worst error / tolerance per hidden file for every stored estimate
control_results.json    every control graded by the real verifier image (reward, failed checks, live or replay)
validation.txt          offline oracle run, five verifier runs on the identical oracle artifact, controls, reward fault
                        probes, exit-path isolation check, regeneration check
facts.txt               every stated range of instruction.md checked against the generator and the shipped files
synthetic_plots.txt     text plots of the synthetic data and the reference against the truth
alternatives.py         the two correct alternatives (alt_mmpp, alt_ar), run live in the verifier as estimator
                        directories with a copy of solution/estimate.py as ref_core.py
smoother_gpt.py, smoother_wrap.py
                        GPT-6's pooled level smoother (generic baseline) and its wrapper (controls smoother_s3 / s15)
controls.py             the control programs packaged for the verifier (replay of stored estimates, baselines,
                        exploits, contract and isolation probes)
replay_answers.json     stored estimates of the negative science controls on the six hidden files (pooled, nolevel,
                        noburst, noinherit, pooled_nolevel from solution/estimate.py switches; smoothers), keyed by
                        SHA-256 of trades.csv; oracle_answers.json: the reference's estimates; fixed_answer.json: dev set 1
collect_answers.py, calibrate_table.py, control_margins.py, facts.py, synthetic_plots.py
                        the scripts that produced the files above
run_controls.py, final_validation.sh, isolation_check.py
                        the verifier-image runs behind validation.txt and control_results.json

The fit outputs and calibration realisations live in the development layout (dev/task-382876/, not uploaded);
`tests/generate_data.py --only NAME --seed-offset K` regenerates every calibration realisation.
