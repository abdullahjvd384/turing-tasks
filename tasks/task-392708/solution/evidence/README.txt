Evidence for impact-weighted-reflexivity (#392708). Cited by README.md.

final_validation.txt    summary of the final validation (compare_runs.py): offline oracle run, five verifier runs on the
                        identical oracle artifact, the two correct alternatives run LIVE, every control, reference vs truth
offline_oracle.txt      offline oracle run: agent image, --network none, solve.sh, sha256 of the collected artifact
determinism/run_1..5/   raw records of the five verifier runs (result.json, reward.txt, ctrf.json, diagnostics.json,
                        run_times.json, pytest_stdout.txt)
alternatives_results.json  the two correct alternatives graded LIVE by the verifier image (reward, checks, per-dataset run
                        seconds); their diagnostics.json / ctrf.json / run_times.json / pytest output in logs/<name>/
control_results.json    every other control graded by the verifier image (reward, failed checks); logs/<name>/
fault_probes.txt        reward fault probes, read-only deliverable probe, in-image regeneration, isolation check (probes.py)
synthetic_plots.txt     text plots of development dataset 1 and the reference's estimate of it (synthetic_plots.py)
calibration_table.txt   every fit of the three correct methods and the tolerance arithmetic (calibrate_table.py)
control_margins.txt     worst error / tolerance per hidden file for every stored estimate (control_margins.py)
facts.txt               every stated range of instruction.md checked against the generator and the shipped files (facts.py)
edge_stress.txt         the reference on the two class-edge datasets (edge_specs.py)

Programs
altcore.py              shared fit loop of the two correct alternatives (imports the reference's role sampler)
mmpp_comparator.py      correct alternative `independent` (8-state Markov-modulated level, Baum-Welch), run live
ar_level_variant.py     correct alternative `ar_level` (log-AR(1) level, banded transitions), run live
run_controls.py         grades a control with the verifier image (docker create / cp / start, no bind mounts); stages
                        the alternatives unmodified in alt/evidence/ next to alt/estimate.py and a runpy entry point
verifier_runs.py        the five verifier runs on one artifact (run_controls.grade)
offline_oracle.py       the offline oracle run (agent image)
probes.py               fault probes, read-only probe, regeneration, isolation check; probe_readonly.py, isolation_check.py
compare_runs.py         writes final_validation.txt
control_sem.py          the switchable stochastic EM behind every negative science control except GPT-6's program
controls.py             the negative / exploit / probe control programs packaged for the verifier (replay of the stored
                        estimates of the NEGATIVE science controls only, baselines, exploits, isolation probes)
replay_answers.json     stored estimates of the negative science controls on the six hidden files, keyed by SHA-256 of
                        trades.csv (the correct alternatives are not in it: they run live)
oracle_answers.json     the reference's stored estimates (exploit / isolation controls); fixed_answer.json: dev set 1
collect_answers.py      builds replay_answers.json, oracle_answers.json and fixed_answer.json from the job records
edge_specs.py           the class-edge specifications
run_queue.py            the job runner behind every stored estimate (SHA-256 of trades.csv before each fit)

The negative science controls were computed by control_sem.py (shipped here: the reference's algorithm with
switches: --weight own / none, --twostage, --aggregate, --bursts off, --level none / smooth:<sd>) and by GPT-6's pooled
smoother program, unchanged, as #393492 ships it in its solution/evidence/smoother_gpt.py (not copied here: a
near-verbatim copy of a sibling task's file), through
run_queue.py (shipped here), which hashes trades.csv before every fit. The calibration scripts were run from
the development layout, where the stored fits and the calibration realisations (generate_data.py --only <spec>
--seed-offset 1) live; they are shipped so that every number can be traced to code.
