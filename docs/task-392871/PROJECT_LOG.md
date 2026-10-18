# Project log — slot #392871: latent failures from two-sided truncated warranty claims

Slug `turing/latent-failure-two-sided-claims-window` (mathematical-sciences / statistics, reliability).
Upload folder `tasks/task-392871/`; generator, calibration, controls in `dev/task-392871/`. Facts
checklist for the author: `docs/task-392871/instruction-facts-checklist.md`.

## 1. Brief and design (2026-10-18)

Author's brief: like #382876, advanced and harder, a different mathematics category, same method; no
blind trials (author's decision); every other rule applies; both models must fail.

Domain: reliability. Vehicles stay in a service network (check-in .. check-out) that used a faulty fluid
batch; latent period (exposure → failure) is the delay; a warranty claim is filed K days after the
failure; **the claims portal recorded claims only from its launch day S to the export day T**; check-outs
stopped after T_B (recall). Built from #392870's verified pipeline (verifier, honest connect/disconnect →
check-in/check-out class, identifiability restrictions, exact bounds) with **fresh latency distributions
(new truths; none equals #382838's or #392870's)**.

**New layer: two-sided truncation of the claim day.** Normaliser Σ_k p_k [F(T+1−k−e) − F(S−k−e)]; the
claim-delay pmf is right- AND left-truncated (observed only if S − O ≤ K ≤ T − O), so it has no closed
form: the reference uses the NPMLE fixed point p_k = n_k / Σ_i 1{k ∈ I_i}/P(I_i); the controls engine
uses an independently written EM (agreement 5e-13). Gradients of both engines checked (< 1e-6).

Probes (`probe_twist.py`, `probe_S*.py`, logs/probe*): with a launch on days 12–18 and growing exposure
the left cut is immaterial (ignoring S errs < 0.03); with launch days 28–32 and growing exposure still
< 0.13. The left cut bites when exposure is high early: declining exposure (r0 = −0.06) with S = 22
→ ignoring S errs +0.27 (median); exposure dipping after day 20 with S = 24 → +0.22 (median), while the
reference errs ≤ 0.06. Final design: hidden_1 (dip, S = 24) and hidden_4 (declining, S = 22) carry the
left-cut trap; the growing sets carry the right-cut trap (failure-day truncation errs up to −0.9 on q95
as in #392870). Traps `right_only` (ignores S) and `failure_trunc` (ignores the claim delay).

## 2. instruction.md (2026-10-18)

Written by the author from the facts checklist. Edits by Claude at the author's request (**disclose in
the AI-assistance statement**): (1) "double-quoted" names/paths → code spans; section labels → Markdown
headings; (2) `\text{check_in}` → `\text{check\_in}` (an unescaped `_` breaks the math rendering);
(3) **factual fix**: "Nothing may be installed during development" → "Packages installed during
development will not be available during grading"; (4) **factual fix**: "no files may be created
outside `/root/estimator/` and the directory passed through `--data-dir`" → "the program must not depend
on files outside ..." (the original contradicted the read-only rule and the permission to write to the
working directory or `/tmp`). Pending: TOL_MEDIAN / TOL_Q95 after calibration.

## 3. Calibration round 1 and the hidden_5 fix (2026-10-18)

Reference round 1 (60 fits): all six pass 10/10; worst errors 0.185 (median, hidden_5: SD 0.083, the
others ≤ 0.127) and 0.313 (q95) → rule (a) median 0.25. hidden_5 alone made the median tolerance looser,
so (as on #382838/#392870) hidden_5 got n 10000 → 12000 and portal start 18 → 14 (both inside the
stated ranges); its reference rows archived (`logs/superseded_hidden_5_calibration_runs.jsonl`) and
re-calibrated; its trap rows from the run in progress (old spec) are discarded and re-run. To save time
(author's request) the steps run in parallel and Harbor runs the oracle once (plus nop).

## 4. Real-file controls round 1: `right_only` passed → hidden_1 / hidden_4 strengthened (2026-10-18)

Tolerances set to 0.20 / 0.40 (rule in `tests/test_state.py`). 26 of 27 controls as expected, but
**`right_only` (portal start ignored, claim day ≤ T only) scored reward 1 on the real hidden files**
(the CLAUDE.md rule "crux survives baselines" forbids this). Per-file errors (`probe_real.py`,
`logs/probe_real_v1.log`): hidden_1 +0.197 / +0.353, hidden_4 +0.015 / −0.308, the other four files
≤ 0.04 / 0.14 (identical to the reference: with $S \le 17$ and growing exposure the left end removes
almost nothing). In calibration it passed all six in 1 of 4 replicates.

Fix (`probe_design.py`, `cands_v2.json`, `logs/probe_design_v2.log`, 2 seeds each): exposure high early so
that many early claims fall before $S$:
- hidden_1 (S = 24): force r0 0.02 with a step to −0.08 at day 20 → constant −0.08; check-ins front-loaded
  (r0 −0.05). right_only +0.65 / +0.91 and +0.71 / +0.99; reference +0.03 / +0.08 and +0.02 / +0.08.
- hidden_4 (S = 22): force r0 −0.06 → −0.09, check-ins r0 −0.05 (step) → −0.06 (constant), claim delays
  FLAT10 → QUICK (mostly 0–2 days). right_only +0.64 and +0.60 on the median; reference within ±0.19.
Latency distributions unchanged, so `ground_truth.json` is unchanged. Rejected: hidden_3 with S = 21 (bias
+0.16..+0.40, not robust), hidden_5 with S = 20 (reference q95 +0.27). Growth bounds re-checked on every
file (`growth_bounds.py`: −0.090 .. +0.290, largest 7-day change 0.142). Old hidden_1/hidden_4
calibration rows archived (`logs/superseded_v1_h1h4_*.jsonl`); both sets re-calibrated (10 reference
replicates, 4 trap replicates) and all 27 controls re-run on the new files.

## 5. Final controls and upload (2026-10-18)

- Re-calibration stopped early at the author's request (time): hidden_1 6 and hidden_4 5 reference replicates
  on the final spec (51 fits in total); the reference's worst errors are unchanged (0.135 / 0.280), so the
  rule still gives 0.20 / 0.40. Trap calibration covers the four unchanged sets (16 fits); for hidden_1 /
  hidden_4 the portal-start trap was simulated separately (`probe_design.py`, 4 fits).
- Real-file controls: only the controls that pass every unchanged file were re-graded (oracle, hist_density,
  state_carry, lingering_process, right_only, smooth_profile, sieve_coarse); every other control fails an
  unchanged, byte-identical file, so its reward carries over (`merge_v2.py`, column "Graded on").
- `right_only` now fails hidden_4 on accuracy (no limit: +1.19 hidden_1, +0.59 hidden_4 on the median).
- `smooth_profile` passes all six final files (no limit: worst +0.14 / +0.25 hidden_2, −0.18 / −0.11
  hidden_4). Three hidden_4 candidates (`cands_v3.json`, `logs/probe_design_v3.log`) could not make it fail
  without breaking the reference (a check-in dip moved the reference median +0.52): it handles every crux
  layer and only smooths the stay-position factors, so it is reclassified as informational (correct-class
  variant), not a crux-skipping trap.
- Machine load (another session's controls on 4 cores) caused 600 s timeouts in hist_density (hidden_6),
  right_only and smooth_profile; hist_density re-run alone scored 1 (999 s).
- hist_density labelled "structurally independent" (separately written likelihood + claim-delay EM,
  histogram density) for the make_upload C2.3a lint.
- Harbor oracle x1 = 1.0 (job 2026-10-18__15-49-53), nop 0.0; regen identical. Zip built by make_upload.
