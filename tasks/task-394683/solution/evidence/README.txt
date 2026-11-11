Evidence for split-order-reflexivity (#394683). Cited by README.md.

final_validation.txt    summary of the final validation (compare_runs.py): offline oracle run, five verifier runs on the
                        identical oracle artifact, the two correct alternatives run LIVE, every control, reference vs truth
offline_oracle.txt      offline oracle run: agent image, --network none, solve.sh, sha256 of the collected artifact
determinism/run_1..5/   raw records of the five verifier runs (result.json, reward.txt, ctrf.json, diagnostics.json,
                        run_times.json, pytest_stdout.txt)
alternatives_results.json  the two correct alternatives graded LIVE by the verifier image (reward, checks, per-dataset run
                        seconds); their diagnostics.json / ctrf.json / run_times.json / pytest output in logs/<name>/
control_results.json    every other control graded by the verifier image (reward, failed checks); logs/<name>/
fault_probes.txt        reward fault probes, read-only deliverable probe, in-image regeneration (probes.py)
isolation_check.txt     exit-path and limit-path isolation check (isolation_check.py, run as root in the verifier image)
synthetic_plots.txt     text plots of development dataset 1 (synthetic_plots.py)
calibration_table.txt   every fit of the three correct methods (reference, mmpp_comparator.py, ar_level_variant.py)
                        and the tolerance arithmetic (calibrate_table.py)
facts.txt               every stated range of instruction.md checked against the generator and the shipped files
                        (facts.py)
edge_stress.txt         reference on four class-edge datasets (edge_specs.py, edge_table.py)
control_margins.txt     worst error / tolerance per hidden file for every stored estimate (control_margins.py)

Programs
mmpp_comparator.py      correct alternative `independent` (finite-state Markov-modulated level), run live
ar_level_variant.py     correct alternative `ar_level` (log-AR(1) level), run live
run_controls.py         grades a control with the verifier image (docker create / cp / start, no bind mounts); stages
                        the two alternatives unmodified in alt/evidence/ next to alt/estimate.py and a runpy entry point
verifier_runs.py        the five verifier runs on one artifact (run_controls.grade)
offline_oracle.py       the offline oracle run (agent image)
probes.py               fault probes, read-only probe, regeneration, isolation check; probe_readonly.py
compare_runs.py         writes final_validation.txt
science_controls.py     v393492, plain, noinherit, nolevel, hourblocks controls
control_sem.py          the switchable stochastic EM behind noinherit (the reference's model with the plan scoring
                        as a switch; mode noplan = #393492's model with a pooled kernel)
meanfield_plan.py       the meanfield control (plans as a Poissonized continuation channel)
smoother_gpt.py         GPT-6's pooled level smoother (from #392739 via #393474, #393534 and #393492), unchanged
controls.py             the negative / exploit / probe control programs packaged for the verifier (replay of the
                        stored estimates of the NEGATIVE science controls only, baselines, exploits, isolation probes)
replay_answers.json     stored estimates of the negative science controls on the six hidden files, keyed by SHA-256 of
                        trades.csv (the correct alternatives are not in it: they run live)
oracle_answers.json     the reference's stored estimates (exploit / isolation controls); fixed_answer.json: dev set 1
collect_answers.py      builds replay_answers.json, oracle_answers.json and fixed_answer.json from the job records
run_queue.py            the job runner that produced every stored estimate (SHA-256 of trades.csv taken before each fit)
edge_specs.py           the class-edge specifications

The calibration scripts were run from the development layout (dev/task-394683/evidence/ and solution/), where the
stored estimates and the calibration realisations (generate_data.py --only <spec> --seed-offset K) live; they are
shipped so that every number can be traced to code.
