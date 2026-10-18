# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Per-dataset error quantiles and pass rates at the tolerances 0.50 (cascade size) / 0.10 (load reduction), with the tolerance rule |
| `calibration_runs.jsonl` | One row per (parameter set, replicate): each estimator's errors against that replicate's truth |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Exit-path isolation, network block, offline oracle run, regeneration check, Harbor oracle and nop |
| `level_bounds.txt` | The disclosed activity-level bounds checked on all nine datasets, with the kernel timescale |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout): processes, files anywhere and IPC objects of the runner audited after each run |
| `network_probe_estimator.py`, `network_block_check.txt` | The no-network filter checked in the verifier image run WITH internet access |
| `mmpp_comparator.py` | The structurally independent comparator (finite-state Markov-modulated level, Baum-Welch) graded as the control `mmpp`; its calibration rows are in `calibration_runs.jsonl` |
| `identifiability.py`, `ident_kernelbounds.py`, `identifiability.json` | Second-order (Whittle) identifiability analysis of the stated model with the shared level's spectrum and the shapes left free: closest alternative per tolerance-sized shift, with free kernels and with the stated kernel ranges |
