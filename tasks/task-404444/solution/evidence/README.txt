Evidence for motivated-response-cascades (#404444). Cited by README.md.

calibration_table.txt   every fit of the four correct methods (reference, mmpp_comparator.py, ar_level_variant.py,
                        exact_variant.py) and the tolerance arithmetic
facts.txt               every stated range of instruction.md checked against the generator and the shipped files
                        (including the level's correlation bound, checked numerically on the capped level)
edge_stress.txt         reference on two class-edge datasets (edge_specs.py)
control_margins.txt     worst error / tolerance per hidden file for every stored estimate
control_results.json    every control graded by the real verifier image (reward, failed checks, CTRF records, the
                        three correct alternatives' per-run seconds and errors from their live runs)
validation.txt          offline oracle run, five verifier runs on the identical oracle artifact, the three correct
                        alternatives run live, reward fault probes, regeneration and isolation checks
synthetic_plots.txt     text plots of the synthetic data and the reference against the generator's values
                        (synthetic_plots.py)
mmpp_comparator.py      structurally independent level model (12-state Markov-modulated level, Baum-Welch)
ar_level_variant.py     correct alternative with a log-AR(1) level (banded forward-filter backward-sample)
exact_variant.py        sensitivity check: the reference without its approximations
                        (all three run live in the verifier from these files, never replayed)
science_controls.py     v393534, nococ, nolevel, plugin30/45/60 controls; control_em.py is the kill-test prototype of
                        the reference with the switches they use; control_v393534.py is #393534's reference, unchanged
smoother_gpt.py         GPT-6's pooled level smoother (from #392739 via #393474 and #393534), input as #393534
controls.py             the control programs packaged for the verifier (replay of stored estimates, baselines,
                        exploits, isolation probes, and the package-rule bypasses: python3 -S / -I with an extended
                        sys.path, a stripped import guard, zipimport of ensurepip's bundled wheels)
replay_answers.json     stored estimates of the negative science controls on the six hidden files, keyed by
                        SHA-256 of calls.csv (replayed by controls.py)
oracle_answers.json     the reference's stored estimates (exploit / isolation controls); fixed_answer.json: dev set 1
run_controls.py         grades every control with the verifier image; final_validation.sh: the final-version run
isolation_check.py      exit-path and resource-limit isolation check (run as root inside the verifier image)
fresh_build.txt         both images built from scratch (--no-cache --pull) equal the validated ones file for file;
                        oracle output and diagnostics.json unchanged (fresh_build_check.sh)
run_queue.py, facts.py, calibrate_table.py, collect_answers.py, control_margins.py, summarize_final.py
                        the job runner that produced every estimate (SHA-256 of calls.csv taken before each fit) and
                        the scripts that produced the tables above

The scripts were run from the development layout (dev/task-404444/evidence/ and solution/), where the stored
estimates and the calibration realisations live; they are shipped so that every number can be traced to code.
