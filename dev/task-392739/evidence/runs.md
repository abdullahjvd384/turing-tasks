# Run records (#392739, contact-centre-repeat-demand) — hardened design (2026-10-18)

The first version was solved by GPT-6 in pass5 run #95333 with a pooled nonparametric smoother of the
shared level. The design was changed (shorter regimes with large jumps, log-sd 1.1, mean dwell
4.7–8.5 min; repeat delays c 3–30 s; half the fresh-demand rates) and accepted only after that
smoother failed at every width on calibration replicates and on the hidden sets
(the experiments and the program are kept in the author's repository).

- **Calibration** (3 replicates × 6 hidden sets; `calibration_table.txt`): reference 18/18 datasets,
  3/3 joint (worst 0.065 / 0.050 / 0.085); smoother σ = 1.5 min and 1 min 0/18 (smallest |Δρ| 0.093);
  per-channel HMM level 0/18; shared AR(1) level 15/18, 1/3 joint.
- **Structurally independent comparator** (finite-state Markov-modulated shared level, Baum–Welch;
  `mmpp_comparator.py`): real verifier on the six hidden sets reward 1, 0 of 26 checks failed (255 s);
  calibration on the same 18 replicates (`calibration_mmpp.jsonl`, reference refitted alongside: identical
  worst errors 0.065 / 0.050 / 0.085) 17/18, 2/3 joint, worst 0.068 / 0.076 / 0.089 (one miss: Δρ +0.076
  on hidden_4 replicate 1).
- **Controls on the verifier as uploaded** (`control_results.json`): reference 1; isolation probes 1;
  smoother σ = 1 / 1.5 / 2 / 6 min 0 (18 of 26 checks failed each); per-channel level 0; empty, no
  excitation, crash, network-dependent, read-truth, symlink, write-reward, reward-daemon 0; coarse
  HMM variant (60-s steps) 0, informational (misses Δρ on hidden_4); no `reward.json` left.
- **Offline oracle check**: agent image builds, no leaks, `solve.sh` with `--network none`: exit 0.
- **Regeneration**: all 18 hidden files and `ground_truth.json` byte for byte in the verifier image.
- **Isolation / network block**: passed on this verifier code (unchanged since 2026-10-17).
- **Harbor nop**: reward 0, no exception (job 2026-10-18__12-27-40).
- **Identifiability** (`identifiability.py --fast`, 79 shifts): second-order alone min KL 0.0 nats,
  median 1.4 (by design: overlapping time scales); identified by the full likelihood (calibration).
